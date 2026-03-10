#include "dram/dram.h"
#include "dram/lambdas.h"

namespace Ramulator {

class SEDRAM : public IDRAM, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IDRAM, SEDRAM, "SEDRAM", "SEDRAM 3D-Stacked DRAM Device Model")

  public:
    /************************************************
     *                Organization Presets
     *
     * 组织含义（对齐 Ramulator2 约定）：
     *   density: 每个 *channel* 的容量（Mb）
     *   dq:      数据位宽（bits）
     *   count:   对应 m_levels 的各层级数量
     *
     * 你 v1 里强调“8GB + 64CH / 512CH”：
     *   - 总容量 8GB = 64Gb = 65536Mb（全器件）
     *   - Ramulator2 的 density 是 per-channel，所以这里做一个“总容量 / channel 数”的拆分：
     *       64CH  -> 每通道 1Gb  -> 1024Mb
     *       512CH -> 每通道 0.125Gb -> 128Mb
     *
     * 这是一种常见研究建模方式：保持总容量不变，扫 channel 并行度。
     ***********************************************/
    inline static const std::map<std::string, Organization> org_presets = {
      //   name               density   DQ    Ch   Ra   Bg  Ba   Ro      Co
      {"SEDRAM_8GB_64CH",    {1024,     128,  {64,  1,  4,  4,  1<<13,  1<<6}}},
      {"SEDRAM_8GB_512CH",   {128,      128,  {512, 1,  4,  4,  1<<13,  1<<6}}},
    };

    /************************************************
     *                Timing Presets
     *
     * 你 v1 的关键差异是：
     *   - rate=500（HBM 是 1000）
     *   - refresh 相关（nRFC/nREFI1B/nXS）被显著缩小
     *
     * Ramulator2 这套 timing 字段与 HBM3.cpp 一致，我沿用同一组 timing 名称，
     * 并提供一个“default”与一个“unlimit_bandwidth”（更激进的列命令间隔）。
     *
     * 注意：这些值更多是“研究型可跑的默认值”，不是 JEDEC 认证值。
     ***********************************************/
    inline static const std::map<std::string, std::vector<int>> timing_presets = {
      //   name                    rate  nBL nCL nRCDRD nRCDWR nRP nRAS nRC nWR nRTPS nRTPL nCWL nCCDS nCCDL nRRDS nRRDL nWTRS nWTRL nRTW nFAW nRFC nRFCSB nREFI nREFISB nRREFD tCK_ps
      {"SEDRAM_default",         { 500,   4,  7,   7,     7,    7,  17, 19,  8,   2,    3,   2,   2,    4,    2,    4,    3,    6,    3,   15,  22,   22,   3900,  3900,   8,   4000}},
      {"SEDRAM_unlimit_bandwidth",{500,   4,  7,   7,     7,    7,  17, 19,  8,   2,    3,   2,   1,    2,    2,    3,    2,    3,    3,   15,  22,   22,   3900,  3900,   8,   4000}},
    };

    /************************************************
     *                Organization
     ***********************************************/
    const int m_internal_prefetch_size = 2;

    // 对齐你 v1：Ch / Ra / Bg / Ba / Ro / Co
    inline static constexpr ImplDef m_levels = {
      "channel", "rank", "bankgroup", "bank", "row", "column",
    };

    /************************************************
     *             Requests & Commands
     ***********************************************/
    inline static constexpr ImplDef m_commands = {
      "ACT",
      "PRE", "PREA",
      "RD",  "WR",  "RDA", "WRA",
      "REFab", "REFsb",
      "RFMab", "RFMsb"
    };

    inline static const ImplLUT m_command_scopes = LUT(
      m_commands, m_levels, {
        {"ACT",   "row"},
        {"PRE",   "bank"},   {"PREA",  "rank"},
        {"RD",    "column"}, {"WR",    "column"}, {"RDA", "column"}, {"WRA", "column"},
        {"REFab", "rank"},   {"REFsb", "bank"},
        {"RFMab", "rank"},   {"RFMsb", "bank"},
      }
    );

    inline static const ImplLUT m_command_meta = LUT<DRAMCommandMeta>(
      m_commands, {
        // open? close? access? refresh?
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
      "read", "write", "all-bank-refresh", "per-bank-refresh", "all-bank-rfm", "per-bank-rfm"
    };

    inline static const ImplLUT m_request_translations = LUT(
      m_requests, m_commands, {
        {"read", "RD"},
        {"write", "WR"},
        {"all-bank-refresh", "REFab"},
        {"per-bank-refresh", "REFsb"},
        {"all-bank-rfm", "RFMab"},
        {"per-bank-rfm", "RFMsb"},
      }
    );

    /************************************************
     *                   Timing
     ***********************************************/
    inline static constexpr ImplDef m_timings = {
      "rate",
      "nBL", "nCL", "nRCDRD", "nRCDWR", "nRP", "nRAS", "nRC", "nWR", "nRTPS", "nRTPL", "nCWL",
      "nCCDS", "nCCDL",
      "nRRDS", "nRRDL",
      "nWTRS", "nWTRL",
      "nRTW",
      "nFAW",
      "nRFC", "nRFCSB", "nREFI", "nREFISB", "nRREFD",
      "tCK_ps"
    };

    /************************************************
     *                 Node States
     ***********************************************/
    inline static constexpr ImplDef m_states = {
      "Opened", "Closed", "N/A", "Refreshing"
    };

    inline static const ImplLUT m_init_states = LUT(
      m_levels, m_states, {
        {"channel",   "N/A"},
        {"rank",      "N/A"},
        {"bankgroup", "N/A"},
        {"bank",      "Closed"},
        {"row",       "Closed"},
        {"column",    "N/A"},
      }
    );

  public:
    struct Node : public DRAMNodeBase<SEDRAM> {
      Node(SEDRAM* dram, Node* parent, int level, int id)
        : DRAMNodeBase<SEDRAM>(dram, parent, level, id) {}
    };

    std::vector<Node*> m_channels;

    FuncMatrix<ActionFunc_t<Node>>  m_actions;
    FuncMatrix<PreqFunc_t<Node>>    m_preqs;
    FuncMatrix<RowhitFunc_t<Node>>  m_rowhits;
    FuncMatrix<RowopenFunc_t<Node>> m_rowopens;

  public:
    void tick() override { m_clk++; };

    void init() override {
      RAMULATOR_DECLARE_SPECS();
      set_organization();
      set_timing_vals();

      set_actions();
      set_preqs();
      set_rowhits();
      set_rowopens();

      create_nodes();
    };

    void issue_command(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      m_channels[channel_id]->update_timing(command, addr_vec, m_clk);
      m_channels[channel_id]->update_states(command, addr_vec, m_clk);
    };

    int get_preq_command(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->get_preq_command(command, addr_vec, m_clk);
    };

    bool check_ready(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_ready(command, addr_vec, m_clk);
    };

    bool check_rowbuffer_hit(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_rowbuffer_hit(command, addr_vec, m_clk);
    };

    bool check_node_open(int command, const AddrVec_t& addr_vec) override {
      int channel_id = addr_vec[m_levels["channel"]];
      return m_channels[channel_id]->check_node_open(command, addr_vec, m_clk);
    };

  private:
    void set_organization() {
      // Channel width（可按你的堆叠 IO 设定）
      m_channel_width = param_group("org").param<int>("channel_width").default_val(64);

      m_organization.count.resize(m_levels.size(), -1);

      // preset
      if (auto preset_name = param_group("org").param<std::string>("preset").optional()) {
        if (org_presets.count(*preset_name) > 0) {
          m_organization = org_presets.at(*preset_name);
        } else {
          throw ConfigurationError("Unrecognized organization preset \"{}\" in {}!", *preset_name, get_name());
        }
      }

      // override
      if (auto dq = param_group("org").param<int>("dq").optional()) {
        m_organization.dq = *dq;
      }

      for (int i = 0; i < m_levels.size(); i++) {
        auto level_name = m_levels(i);
        if (auto sz = param_group("org").param<int>(level_name).optional()) {
          m_organization.count[i] = *sz;
        }
      }

      if (auto density = param_group("org").param<int>("density").optional()) {
        m_organization.density = *density;
      }

      // sanity: per-channel density must match count-product
      size_t _density =
        size_t(m_organization.count[m_levels["rank"]]) *
        size_t(m_organization.count[m_levels["bankgroup"]]) *
        size_t(m_organization.count[m_levels["bank"]]) *
        size_t(m_organization.count[m_levels["row"]]) *
        size_t(m_organization.count[m_levels["column"]]) *
        size_t(m_organization.dq);
      _density >>= 20;
      if (m_organization.density != _density) {
        throw ConfigurationError(
          "Calculated {} channel density {} Mb does not equal the provided density {} Mb!",
          get_name(), _density, m_organization.density
        );
      }
    }

    void set_timing_vals() {
      m_timing_vals.resize(m_timings.size(), -1);

      bool preset_provided = false;
      if (auto preset_name = param_group("timing").param<std::string>("preset").optional()) {
        if (timing_presets.count(*preset_name) > 0) {
          m_timing_vals = timing_presets.at(*preset_name);
          preset_provided = true;
        } else {
          throw ConfigurationError("Unrecognized timing preset \"{}\" in {}!", *preset_name, get_name());
        }
      }

      // allow overriding rate only if no preset
      if (auto rate = param_group("timing").param<int>("rate").optional()) {
        if (preset_provided) {
          throw ConfigurationError("Cannot change the transfer rate of {} when using a speed preset !", get_name());
        }
        m_timing_vals("rate") = *rate;
      }

      int tCK_ps = int(1E6 / (m_timing_vals("rate") / 2.0));
      m_timing_vals("tCK_ps") = tCK_ps;

      // —— refresh：给一个“与 v1 的 nRFC=22@500MT/s 相近”的默认（约 88ns）——
      // 你若有更真实/更细的 SEDRAM 刷新模型，可直接改这里或通过 YAML 覆盖 nRFC/nREFI。
      // tRFC (ns) -> nRFC (cycles)
      const int tRFC_ns = 88;
      m_timing_vals("nRFC")   = JEDEC_rounding(tRFC_ns, tCK_ps);
      m_timing_vals("nRFCSB") = m_timing_vals("nRFC");

      // overwrite with user provided (except rate, tCK)
      for (int i = 1; i < m_timings.size() - 1; i++) {
        auto timing_name = std::string(m_timings(i));
        if (auto provided_n = param_group("timing").param<int>(timing_name).optional()) {
          m_timing_vals(i) = *provided_n;
        } else {
          auto tname = timing_name;
          tname.replace(0, 1, "t"); // nXXX -> tXXX
          if (auto provided_t = param_group("timing").param<float>(tname).optional()) {
            m_timing_vals(i) = JEDEC_rounding(*provided_t, tCK_ps);
          }
        }
      }

      for (int i = 0; i < m_timing_vals.size(); i++) {
        if (m_timing_vals(i) == -1) {
          throw ConfigurationError("In \"{}\", timing {} is not specified!", get_name(), m_timings(i));
        }
      }

      m_read_latency = m_timing_vals("nCL") + m_timing_vals("nBL");

      #define V(timing) (m_timing_vals(timing))

      // Timing constraints（结构对齐 HBM3.cpp，但把 pseudochannel → rank，并补上 channel 的数据总线占用）
      populate_timingcons(this, {
        /*** Channel ***/
        // 简化：数据总线占用（对齐你 v1 在 Channel 上做 nBL）
        {.level = "channel", .preceding = {"RD", "RDA"}, .following = {"RD", "RDA"}, .latency = V("nBL")},
        {.level = "channel", .preceding = {"WR", "WRA"}, .following = {"WR", "WRA"}, .latency = V("nBL")},

        /*** Rank ***/
        // RAS <-> RAS
        {.level = "rank", .preceding = {"ACT"}, .following = {"ACT"}, .latency = V("nRRDS")},
        {.level = "rank", .preceding = {"ACT"}, .following = {"ACT"}, .latency = V("nFAW"), .window = 4},

        // CAS <-> CAS (rank-level)
        {.level = "rank", .preceding = {"RD", "RDA"}, .following = {"RD", "RDA"}, .latency = V("nCCDS")},
        {.level = "rank", .preceding = {"WR", "WRA"}, .following = {"WR", "WRA"}, .latency = V("nCCDS")},
        {.level = "rank", .preceding = {"RD", "RDA"}, .following = {"WR", "WRA"}, .latency = V("nCL") + V("nBL") + 2 - V("nCWL")},
        {.level = "rank", .preceding = {"WR", "WRA"}, .following = {"RD", "RDA"}, .latency = V("nCWL") + V("nBL") + V("nWTRS")},

        // CAS <-> PREA (rank)
        {.level = "rank", .preceding = {"RD"}, .following = {"PREA"}, .latency = V("nRTPS")},
        {.level = "rank", .preceding = {"WR"}, .following = {"PREA"}, .latency = V("nCWL") + V("nBL") + V("nWR")},

        // PREA/REFab
        {.level = "rank", .preceding = {"PRE", "PREA"}, .following = {"REFab", "RFMab"}, .latency = V("nRP")},
        {.level = "rank", .preceding = {"REFab", "RFMab"}, .following = {"ACT", "REFsb", "RFMsb"}, .latency = V("nRFC")},

        /*** Same Bank Group ***/
        {.level = "bankgroup", .preceding = {"RD", "RDA"}, .following = {"RD", "RDA"}, .latency = V("nCCDL")},
        {.level = "bankgroup", .preceding = {"WR", "WRA"}, .following = {"WR", "WRA"}, .latency = V("nCCDL")},
        {.level = "bankgroup", .preceding = {"WR", "WRA"}, .following = {"RD", "RDA"}, .latency = V("nCWL") + V("nBL") + V("nWTRL")},
        {.level = "bankgroup", .preceding = {"ACT"}, .following = {"ACT"}, .latency = V("nRRDL")},

        /*** Bank ***/
        {.level = "bank", .preceding = {"ACT"}, .following = {"ACT"}, .latency = V("nRC")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"RD", "RDA"}, .latency = V("nRCDRD")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"WR", "WRA"}, .latency = V("nRCDWR")},
        {.level = "bank", .preceding = {"ACT"}, .following = {"PRE"}, .latency = V("nRAS")},
        {.level = "bank", .preceding = {"PRE"}, .following = {"ACT"}, .latency = V("nRP")},
        {.level = "bank", .preceding = {"RD"},  .following = {"PRE"}, .latency = V("nRTPL")},
        {.level = "bank", .preceding = {"WR"},  .following = {"PRE"}, .latency = V("nCWL") + V("nBL") + V("nWR")},
        {.level = "bank", .preceding = {"RDA"}, .following = {"ACT", "REFsb", "RFMsb"}, .latency = V("nRTPL") + V("nRP")},
        {.level = "bank", .preceding = {"WRA"}, .following = {"ACT", "REFsb", "RFMsb"}, .latency = V("nCWL") + V("nBL") + V("nWR") + V("nRP")},
      });

      #undef V
    }

    void set_actions() {
      m_actions.resize(m_levels.size(), std::vector<ActionFunc_t<Node>>(m_commands.size()));

      // Rank-level PREA
      m_actions[m_levels["rank"]][m_commands["PREA"]] = Lambdas::Action::Rank::PREab<SEDRAM>;

      // Bank-level open/close
      m_actions[m_levels["bank"]][m_commands["ACT"]] = Lambdas::Action::Bank::ACT<SEDRAM>;
      m_actions[m_levels["bank"]][m_commands["PRE"]] = Lambdas::Action::Bank::PRE<SEDRAM>;
      m_actions[m_levels["bank"]][m_commands["RDA"]] = Lambdas::Action::Bank::PRE<SEDRAM>;
      m_actions[m_levels["bank"]][m_commands["WRA"]] = Lambdas::Action::Bank::PRE<SEDRAM>;
    }

    void set_preqs() {
      m_preqs.resize(m_levels.size(), std::vector<PreqFunc_t<Node>>(m_commands.size()));

      // REFab needs all banks closed within a rank
      m_preqs[m_levels["rank"]][m_commands["REFab"]] = Lambdas::Preq::Rank::RequireAllBanksClosed<SEDRAM>;

      // per-bank refresh
      m_preqs[m_levels["bank"]][m_commands["REFsb"]] = Lambdas::Preq::Bank::RequireBankClosed<SEDRAM>;

      // RD/WR need row open
      m_preqs[m_levels["bank"]][m_commands["RD"]] = Lambdas::Preq::Bank::RequireRowOpen<SEDRAM>;
      m_preqs[m_levels["bank"]][m_commands["WR"]] = Lambdas::Preq::Bank::RequireRowOpen<SEDRAM>;
    }

    void set_rowhits() {
      m_rowhits.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));
      m_rowhits[m_levels["bank"]][m_commands["RD"]] = Lambdas::RowHit::Bank::RDWR<SEDRAM>;
      m_rowhits[m_levels["bank"]][m_commands["WR"]] = Lambdas::RowHit::Bank::RDWR<SEDRAM>;
    }

    void set_rowopens() {
      m_rowopens.resize(m_levels.size(), std::vector<RowhitFunc_t<Node>>(m_commands.size()));
      m_rowopens[m_levels["bank"]][m_commands["RD"]] = Lambdas::RowOpen::Bank::RDWR<SEDRAM>;
      m_rowopens[m_levels["bank"]][m_commands["WR"]] = Lambdas::RowOpen::Bank::RDWR<SEDRAM>;
    }

    void create_nodes() {
      int num_channels = m_organization.count[m_levels["channel"]];
      for (int i = 0; i < num_channels; i++) {
        Node* channel = new Node(this, nullptr, 0, i);
        m_channels.push_back(channel);
      }
    }
};

} // namespace Ramulator