#include "dram/dram.h"
#include "dram/lambdas.h"

namespace Ramulator {

class TDDRAM : public IDRAM, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(
    IDRAM, TDDRAM, "TDDRAM", "Hybrid-bonded 3D DRAM device model")

  public:
    inline static const std::map<std::string, Organization> org_presets = {
      // density is per channel. 16 banks * 8192 rows * 64 columns * 256 bits
      // gives 2048 Mb/channel. Eight channels provide 2 GiB per PE.
      // A singleton rank keeps Ramulator2's refresh manager active without
      // changing the requested 8-channel, 16-bank/channel organization.
      // name                 density DQ   Ch Ra Ba      Ro      Co
      {"TDDRAM_2GB_8CH",     {2048, 256, {8, 1, 16, 1 << 13, 1 << 6}}},
    };

    inline static const std::map<std::string, std::vector<int>> timing_presets = {
      // rate nBL nCL nRCDRD nRCDWR nRP nRAS nRC nWR nRTPS nRTPL nCWL
      // nCCDS nCCDL nRRDS nRRDL nWTRS nWTRL nRTW nFAW nRFC nRFCSB
      // nREFI nREFISB nRREFD tCK_ps
      // rate=1000 MT/s maps to a 500 MHz core clock (tCK=2 ns).
      {"TDDRAM_500MHz", {
        1000, 1, 7, 7, 7, 7, 14, 21, 8, 4, 4, 4,
        1, 1, 2, 2, 4, 4, 6, 15, 175, 80, 3900, 3900, 4, 2000
      }},
    };

    // A column command transfers one 256-bit (32-byte) unit.
    const int m_internal_prefetch_size = 1;

    inline static constexpr ImplDef m_levels = {
      "channel", "rank", "bank", "row", "column",
    };

    inline static constexpr ImplDef m_commands = {
      "ACT", "PRE", "PREA", "RD", "WR", "RDA", "WRA",
      "REFab", "REFsb", "RFMab", "RFMsb"
    };

    inline static const ImplLUT m_command_scopes = LUT(
      m_commands, m_levels, {
        {"ACT", "row"},
        {"PRE", "bank"}, {"PREA", "channel"},
        {"RD", "column"}, {"WR", "column"},
        {"RDA", "column"}, {"WRA", "column"},
        {"REFab", "channel"}, {"REFsb", "bank"},
        {"RFMab", "channel"}, {"RFMsb", "bank"},
      }
    );

    inline static const ImplLUT m_command_meta = LUT<DRAMCommandMeta>(
      m_commands, {
        {"ACT",   {true,  false, false, false}},
        {"PRE",   {false, true,  false, false}},
        {"PREA",  {false, true,  false, false}},
        {"RD",    {false, false, true,  false}},
        {"WR",    {false, false, true,  false}},
        {"RDA",   {false, true,  true,  false}},
        {"WRA",   {false, true,  true,  false}},
        {"REFab", {false, false, false, true }},
        {"REFsb", {false, false, false, true }},
        {"RFMab", {false, false, false, true }},
        {"RFMsb", {false, false, false, true }},
      }
    );

    inline static constexpr ImplDef m_requests = {
      "read", "write", "all-bank-refresh", "per-bank-refresh",
      "all-bank-rfm", "per-bank-rfm"
    };

    inline static const ImplLUT m_request_translations = LUT(
      m_requests, m_commands, {
        {"read", "RD"}, {"write", "WR"},
        {"all-bank-refresh", "REFab"}, {"per-bank-refresh", "REFsb"},
        {"all-bank-rfm", "RFMab"}, {"per-bank-rfm", "RFMsb"},
      }
    );

    inline static constexpr ImplDef m_timings = {
      "rate", "nBL", "nCL", "nRCDRD", "nRCDWR", "nRP", "nRAS",
      "nRC", "nWR", "nRTPS", "nRTPL", "nCWL", "nCCDS", "nCCDL",
      "nRRDS", "nRRDL", "nWTRS", "nWTRL", "nRTW", "nFAW", "nRFC",
      "nRFCSB", "nREFI", "nREFISB", "nRREFD", "tCK_ps"
    };

    inline static constexpr ImplDef m_states = {
      "Opened", "Closed", "N/A", "Refreshing"
    };

    inline static const ImplLUT m_init_states = LUT(
      m_levels, m_states, {
        {"channel", "N/A"}, {"rank", "N/A"}, {"bank", "Closed"},
        {"row", "Closed"}, {"column", "N/A"},
      }
    );

  public:
    struct Node : public DRAMNodeBase<TDDRAM> {
      Node(TDDRAM* dram, Node* parent, int level, int id)
        : DRAMNodeBase<TDDRAM>(dram, parent, level, id) {}
    };

    std::vector<Node*> m_channels;
    FuncMatrix<ActionFunc_t<Node>> m_actions;
    FuncMatrix<PreqFunc_t<Node>> m_preqs;
    FuncMatrix<RowhitFunc_t<Node>> m_rowhits;
    FuncMatrix<RowopenFunc_t<Node>> m_rowopens;

    void tick() override { m_clk++; }

    void init() override {
      RAMULATOR_DECLARE_SPECS();
      set_organization();
      set_timing_vals();
      set_actions();
      set_preqs();
      set_rowhits();
      set_rowopens();
      create_nodes();
    }

    void issue_command(int command, const AddrVec_t& addr_vec) override {
      auto* channel = m_channels[addr_vec[m_levels["channel"]]];
      channel->update_timing(command, addr_vec, m_clk);
      channel->update_states(command, addr_vec, m_clk);
    }

    int get_preq_command(int command, const AddrVec_t& addr_vec) override {
      return m_channels[addr_vec[m_levels["channel"]]]
        ->get_preq_command(command, addr_vec, m_clk);
    }

    bool check_ready(int command, const AddrVec_t& addr_vec) override {
      return m_channels[addr_vec[m_levels["channel"]]]
        ->check_ready(command, addr_vec, m_clk);
    }

    bool check_rowbuffer_hit(int command, const AddrVec_t& addr_vec) override {
      return m_channels[addr_vec[m_levels["channel"]]]
        ->check_rowbuffer_hit(command, addr_vec, m_clk);
    }

    bool check_node_open(int command, const AddrVec_t& addr_vec) override {
      return m_channels[addr_vec[m_levels["channel"]]]
        ->check_node_open(command, addr_vec, m_clk);
    }

  private:
    void set_organization() {
      m_channel_width = param_group("org").param<int>("channel_width").default_val(256);
      m_organization.count.resize(m_levels.size(), -1);

      if (auto preset = param_group("org").param<std::string>("preset").optional()) {
        if (!org_presets.count(*preset)) {
          throw ConfigurationError(
            "Unrecognized organization preset \"{}\" in {}!", *preset, get_name());
        }
        m_organization = org_presets.at(*preset);
      }

      if (auto dq = param_group("org").param<int>("dq").optional()) {
        m_organization.dq = *dq;
      }
      for (int i = 0; i < m_levels.size(); i++) {
        if (auto size = param_group("org").param<int>(m_levels(i)).optional()) {
          m_organization.count[i] = *size;
        }
      }
      if (auto density = param_group("org").param<int>("density").optional()) {
        m_organization.density = *density;
      }

      size_t density = size_t(m_organization.count[m_levels["bank"]]) *
                       size_t(m_organization.count[m_levels["row"]]) *
                       size_t(m_organization.count[m_levels["column"]]) *
                       size_t(m_organization.dq);
      density >>= 20;
      if (m_organization.density != density) {
        throw ConfigurationError(
          "Calculated {} channel density {} Mb does not equal {} Mb!",
          get_name(), density, m_organization.density);
      }
    }

    void set_timing_vals() {
      m_timing_vals.resize(m_timings.size(), -1);
      bool preset_provided = false;
      if (auto preset = param_group("timing").param<std::string>("preset").optional()) {
        if (!timing_presets.count(*preset)) {
          throw ConfigurationError(
            "Unrecognized timing preset \"{}\" in {}!", *preset, get_name());
        }
        m_timing_vals = timing_presets.at(*preset);
        preset_provided = true;
      }

      if (auto rate = param_group("timing").param<int>("rate").optional()) {
        if (preset_provided) {
          throw ConfigurationError(
            "Cannot change the transfer rate of {} when using a speed preset!",
            get_name());
        }
        m_timing_vals("rate") = *rate;
      }
      int tCK_ps = int(1E6 / (m_timing_vals("rate") / 2.0));
      m_timing_vals("tCK_ps") = tCK_ps;

      for (int i = 1; i < m_timings.size() - 1; i++) {
        std::string timing_name(m_timings(i));
        if (auto cycles = param_group("timing").param<int>(timing_name).optional()) {
          m_timing_vals(i) = *cycles;
          continue;
        }
        timing_name.replace(0, 1, "t");
        if (auto ns = param_group("timing").param<float>(timing_name).optional()) {
          m_timing_vals(i) = JEDEC_rounding(*ns, tCK_ps);
        }
      }

      for (int i = 0; i < m_timing_vals.size(); i++) {
        if (m_timing_vals(i) == -1) {
          throw ConfigurationError(
            "In \"{}\", timing {} is not specified!", get_name(), m_timings(i));
        }
      }
      m_read_latency = m_timing_vals("nCL") + m_timing_vals("nBL");

      #define V(name) (m_timing_vals(name))
      populate_timingcons(this, {
        // ACT constraints are shared by the 16 banks in a physical channel.
        {.level = "channel", .preceding = {"ACT"}, .following = {"ACT"},
         .latency = V("nRRDS")},
        {.level = "channel", .preceding = {"ACT"}, .following = {"ACT"},
         .latency = V("nFAW"), .window = 4},
        {.level = "channel", .preceding = {"ACT"}, .following = {"PREA"},
         .latency = V("nRAS")},
        {.level = "channel", .preceding = {"PREA"}, .following = {"ACT"},
         .latency = V("nRP")},
        {.level = "channel", .preceding = {"PRE", "PREA"},
         .following = {"REFab", "RFMab"}, .latency = V("nRP")},
        {.level = "channel", .preceding = {"REFab", "RFMab"},
         .following = {"ACT", "REFsb", "RFMsb"}, .latency = V("nRFC")},

        {.level = "bank", .preceding = {"ACT"}, .following = {"ACT"},
         .latency = V("nRC")},
        // Each bank exposes an independent 256-bit Column I/O path.
        {.level = "bank", .preceding = {"RD", "RDA"},
         .following = {"RD", "RDA"}, .latency = V("nCCDS")},
        {.level = "bank", .preceding = {"WR", "WRA"},
         .following = {"WR", "WRA"}, .latency = V("nCCDS")},
        {.level = "bank", .preceding = {"RD", "RDA"},
         .following = {"WR", "WRA"},
         .latency = V("nCL") + V("nBL") + 2 - V("nCWL")},
        {.level = "bank", .preceding = {"WR", "WRA"},
         .following = {"RD", "RDA"},
         .latency = V("nCWL") + V("nBL") + V("nWTRS")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"RD", "RDA"},
         .latency = V("nRCDRD")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"WR", "WRA"},
         .latency = V("nRCDWR")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"PRE"},
         .latency = V("nRAS")},
        {.level = "bank", .preceding = {"PRE"}, .following = {"ACT"},
         .latency = V("nRP")},
        {.level = "bank", .preceding = {"RD"}, .following = {"PRE"},
         .latency = V("nRTPL")},
        {.level = "bank", .preceding = {"WR"}, .following = {"PRE"},
         .latency = V("nCWL") + V("nBL") + V("nWR")},
        {.level = "bank", .preceding = {"RDA"},
         .following = {"ACT", "REFsb", "RFMsb"},
         .latency = V("nRTPL") + V("nRP")},
        {.level = "bank", .preceding = {"WRA"},
         .following = {"ACT", "REFsb", "RFMsb"},
         .latency = V("nCWL") + V("nBL") + V("nWR") + V("nRP")},
      });
      #undef V
    }

    void set_actions() {
      m_actions.resize(m_levels.size(), std::vector<ActionFunc_t<Node>>(m_commands.size()));
      m_actions[m_levels["channel"]][m_commands["PREA"]] =
        Lambdas::Action::Channel::PREab<TDDRAM>;
      m_actions[m_levels["bank"]][m_commands["ACT"]] = Lambdas::Action::Bank::ACT<TDDRAM>;
      m_actions[m_levels["bank"]][m_commands["PRE"]] = Lambdas::Action::Bank::PRE<TDDRAM>;
      m_actions[m_levels["bank"]][m_commands["RDA"]] = Lambdas::Action::Bank::PRE<TDDRAM>;
      m_actions[m_levels["bank"]][m_commands["WRA"]] = Lambdas::Action::Bank::PRE<TDDRAM>;
    }

    void set_preqs() {
      m_preqs.resize(m_levels.size(), std::vector<PreqFunc_t<Node>>(m_commands.size()));
      m_preqs[m_levels["channel"]][m_commands["REFab"]] =
        Lambdas::Preq::Channel::RequireAllBanksClosed<TDDRAM>;
      m_preqs[m_levels["bank"]][m_commands["REFsb"]] =
        Lambdas::Preq::Bank::RequireBankClosed<TDDRAM>;
      m_preqs[m_levels["bank"]][m_commands["RD"]] =
        Lambdas::Preq::Bank::RequireRowOpen<TDDRAM>;
      m_preqs[m_levels["bank"]][m_commands["WR"]] =
        Lambdas::Preq::Bank::RequireRowOpen<TDDRAM>;
    }

    void set_rowhits() {
      m_rowhits.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));
      m_rowhits[m_levels["bank"]][m_commands["RD"]] = Lambdas::RowHit::Bank::RDWR<TDDRAM>;
      m_rowhits[m_levels["bank"]][m_commands["WR"]] = Lambdas::RowHit::Bank::RDWR<TDDRAM>;
    }

    void set_rowopens() {
      m_rowopens.resize(m_levels.size(), std::vector<RowopenFunc_t<Node>>(m_commands.size()));
      m_rowopens[m_levels["bank"]][m_commands["RD"]] = Lambdas::RowOpen::Bank::RDWR<TDDRAM>;
      m_rowopens[m_levels["bank"]][m_commands["WR"]] = Lambdas::RowOpen::Bank::RDWR<TDDRAM>;
    }

    void create_nodes() {
      int channels = m_organization.count[m_levels["channel"]];
      for (int channel = 0; channel < channels; channel++) {
        m_channels.push_back(new Node(this, nullptr, 0, channel));
      }
    }
};

} // namespace Ramulator
