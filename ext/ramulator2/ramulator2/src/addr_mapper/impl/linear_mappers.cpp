#include <vector>

#include "base/base.h"
#include "dram/dram.h"
#include "addr_mapper/addr_mapper.h"
#include "memory_system/memory_system.h"

// namespace Ramulator {

// class LinearMapperBase : public IAddrMapper {
//   public:
//     IDRAM* m_dram = nullptr;

//     int m_num_levels = -1;          // How many levels in the hierarchy?
//     std::vector<int> m_addr_bits;   // How many address bits for each level in the hierarchy?
//     Addr_t m_tx_offset = -1;

//     int m_col_bits_idx = -1;
//     int m_row_bits_idx = -1;


//   protected:
//     void setup(IFrontEnd* frontend, IMemorySystem* memory_system) {
//       m_dram = memory_system->get_ifce<IDRAM>();

//       // Populate m_addr_bits vector with the number of address bits for each level in the hierachy
//       const auto& count = m_dram->m_organization.count;
//       m_num_levels = count.size();
//       m_addr_bits.resize(m_num_levels);
//       for (size_t level = 0; level < m_addr_bits.size(); level++) {
//         m_addr_bits[level] = calc_log2(count[level]);
//       }

//       // Last (Column) address have the granularity of the prefetch size
//       m_addr_bits[m_num_levels - 1] -= calc_log2(m_dram->m_internal_prefetch_size);

//       int tx_bytes = m_dram->m_internal_prefetch_size * m_dram->m_channel_width / 8;
//       m_tx_offset = calc_log2(tx_bytes);

//       // Determine where are the row and col bits for ChRaBaRoCo and RoBaRaCoCh
//       try {
//         m_row_bits_idx = m_dram->m_levels("row");
//       } catch (const std::out_of_range& r) {
//         throw std::runtime_error(fmt::format("Organization \"row\" not found in the spec, cannot use linear mapping!"));
//       }

//       // Assume column is always the last level
//       m_col_bits_idx = m_num_levels - 1;
//     }

// };


// class ChRaBaRoCo final : public LinearMapperBase, public Implementation {
//   RAMULATOR_REGISTER_IMPLEMENTATION(IAddrMapper, ChRaBaRoCo, "ChRaBaRoCo", "Applies a trival mapping to the address.");

//   public:
//     void init() override { };

//     void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
//       LinearMapperBase::setup(frontend, memory_system);
//     }

//     void apply(Request& req) override {
//       req.addr_vec.resize(m_num_levels, -1);
//       Addr_t addr = req.addr >> m_tx_offset;
//       for (int i = m_addr_bits.size() - 1; i >= 0; i--) {
//         req.addr_vec[i] = slice_lower_bits(addr, m_addr_bits[i]);
//       }
//     }
// };


// class RoBaRaCoCh final : public LinearMapperBase, public Implementation {
//   RAMULATOR_REGISTER_IMPLEMENTATION(IAddrMapper, RoBaRaCoCh, "RoBaRaCoCh", "Applies a RoBaRaCoCh mapping to the address.");

//   public:
//     void init() override { };

//     void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
//       LinearMapperBase::setup(frontend, memory_system);
//     }

//     void apply(Request& req) override {
//       req.addr_vec.resize(m_num_levels, -1);
//       Addr_t addr = req.addr >> m_tx_offset;
//       req.addr_vec[0] = slice_lower_bits(addr, m_addr_bits[0]);
//       req.addr_vec[m_addr_bits.size() - 1] = slice_lower_bits(addr, m_addr_bits[m_addr_bits.size() - 1]);
//       for (int i = 1; i <= m_row_bits_idx; i++) {
//         req.addr_vec[i] = slice_lower_bits(addr, m_addr_bits[i]);
//       }
//     }
// };


namespace Ramulator {

class LinearMapperBase : public IAddrMapper {
  public:
    IDRAM* m_dram = nullptr;

    int m_num_levels = -1;
    std::vector<int> m_addr_bits;
    Addr_t m_tx_offset = -1;

    int m_col_bits_idx = -1;
    int m_row_bits_idx = -1;
    int m_ch_bits_idx  = -1;
    int m_ra_bits_idx  = -1;
    int m_ba_bits_idx  = -1;

  protected:
    int find_level_idx(std::initializer_list<const char*> names, bool required = true) {
      for (auto n : names) {
        try {
          return m_dram->m_levels(n);
        } catch (const std::out_of_range&) {}
      }
      if (required) {
        throw std::runtime_error("Required DRAM level not found in spec.");
      }
      return -1;
    }

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) {
      m_dram = memory_system->get_ifce<IDRAM>();

      const auto& count = m_dram->m_organization.count;
      m_num_levels = static_cast<int>(count.size());
      m_addr_bits.resize(m_num_levels);
      for (int level = 0; level < m_num_levels; level++) {
        m_addr_bits[level] = calc_log2(count[level]);
      }

      bool channel_falls_back_to_bank = false;
      m_ch_bits_idx  = find_level_idx({"channel", "ch"}, false);
      if (m_ch_bits_idx < 0) {
        // Some custom DRAM models (e.g., TDDRAM) use bank as the top-level dispatch dimension.
        m_ch_bits_idx = find_level_idx({"bank", "ba"});
        channel_falls_back_to_bank = true;
      }
      m_ra_bits_idx  = find_level_idx({"rank", "ra"}, false);
      m_ba_bits_idx = channel_falls_back_to_bank
        ? -1
        : find_level_idx({"bank", "ba"}, false);
      m_row_bits_idx = find_level_idx({"row", "ro"});
      m_col_bits_idx = find_level_idx({"column", "col", "co"});

      // 以前这里写死最后一层是 column；对 3DDRAM 可能错误
      m_addr_bits[m_col_bits_idx] -= calc_log2(m_dram->m_internal_prefetch_size);

      int tx_bytes = m_dram->m_internal_prefetch_size * m_dram->m_channel_width / 8;
      m_tx_offset = calc_log2(tx_bytes);
    }
};


class ChRaBaRoCo final : public LinearMapperBase, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IAddrMapper, ChRaBaRoCo, "ChRaBaRoCo", "Applies a trival mapping to the address.");

  public:
    void init() override { };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      LinearMapperBase::setup(frontend, memory_system);
    }

    void apply(Request& req) override {
      req.addr_vec.assign(m_num_levels, -1);
      Addr_t addr = req.addr >> m_tx_offset;

      // 低位到高位按 Ch->Ra->Ba->Ro->Co 分配
      std::vector<int> order = {m_ch_bits_idx, m_ra_bits_idx, m_ba_bits_idx, m_row_bits_idx, m_col_bits_idx};
      for (int idx : order) {
        if (idx >= 0 && m_addr_bits[idx] > 0) {
          req.addr_vec[idx] = slice_lower_bits(addr, m_addr_bits[idx]);
        }
      }

      // 其余层级顺序填充，避免残留 -1
      for (int i = 0; i < m_num_levels; i++) {
        if (req.addr_vec[i] == -1) {
          req.addr_vec[i] = (m_addr_bits[i] > 0) ? slice_lower_bits(addr, m_addr_bits[i]) : 0;
        }
      }
    }
};


class RoBaRaCoCh final : public LinearMapperBase, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IAddrMapper, RoBaRaCoCh, "RoBaRaCoCh", "Applies a RoBaRaCoCh mapping to the address.");

  public:
    void init() override { };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      LinearMapperBase::setup(frontend, memory_system);
    }

    void apply(Request& req) override {
      req.addr_vec.assign(m_num_levels, -1);
      Addr_t addr = req.addr >> m_tx_offset;

      // 低位到高位按 Ro->Ba->Ra->Co->Ch 分配
      std::vector<int> order = {m_row_bits_idx, m_ba_bits_idx, m_ra_bits_idx, m_col_bits_idx, m_ch_bits_idx};
      for (int idx : order) {
        if (idx >= 0 && m_addr_bits[idx] > 0) {
          req.addr_vec[idx] = slice_lower_bits(addr, m_addr_bits[idx]);
        }
      }

      for (int i = 0; i < m_num_levels; i++) {
        if (req.addr_vec[i] == -1) {
          req.addr_vec[i] = (m_addr_bits[i] > 0) ? slice_lower_bits(addr, m_addr_bits[i]) : 0;
        }
      }
    }
};

class ChBaCoRo final : public LinearMapperBase, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(
    IAddrMapper, ChBaCoRo, "ChBaCoRo",
    "Interleaves sequential transactions across channels and banks, then columns.");

  public:
    void init() override { };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      LinearMapperBase::setup(frontend, memory_system);
    }

    void apply(Request& req) override {
      req.addr_vec.assign(m_num_levels, -1);
      Addr_t addr = req.addr >> m_tx_offset;

      // Low to high address bits: channel, bank, column, row. This lets a
      // sequential stream use all eight channels and all sixteen banks while
      // retaining 2 KiB row locality within each bank.
      std::vector<int> order = {
        m_ch_bits_idx, m_ba_bits_idx, m_col_bits_idx, m_row_bits_idx
      };
      for (int idx : order) {
        if (idx >= 0 && m_addr_bits[idx] > 0) {
          req.addr_vec[idx] = slice_lower_bits(addr, m_addr_bits[idx]);
        }
      }
      for (int i = 0; i < m_num_levels; i++) {
        if (req.addr_vec[i] == -1) {
          req.addr_vec[i] = 0;
        }
      }
    }
};

class MOP4CLXOR final : public LinearMapperBase, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IAddrMapper, MOP4CLXOR, "MOP4CLXOR", "Applies a MOP4CLXOR mapping to the address.");

  public:
    void init() override { };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override {
      LinearMapperBase::setup(frontend, memory_system);
    }

    void apply(Request& req) override {
      req.addr_vec.resize(m_num_levels, -1);
      Addr_t addr = req.addr >> m_tx_offset;
      req.addr_vec[m_col_bits_idx] = slice_lower_bits(addr, 2);
      for (int lvl = 0 ; lvl < m_row_bits_idx ; lvl++)
          req.addr_vec[lvl] = slice_lower_bits(addr, m_addr_bits[lvl]);
      req.addr_vec[m_col_bits_idx] += slice_lower_bits(addr, m_addr_bits[m_col_bits_idx]-2) << 2;
      req.addr_vec[m_row_bits_idx] = (int) addr;

      int row_xor_index = 0; 
      for (int lvl = 0 ; lvl < m_col_bits_idx ; lvl++){
        if (m_addr_bits[lvl] > 0){
          int mask = (req.addr_vec[m_col_bits_idx] >> row_xor_index) & ((1<<m_addr_bits[lvl])-1);
          req.addr_vec[lvl] = req.addr_vec[lvl] xor mask;
          row_xor_index += m_addr_bits[lvl];
        }
      }
    }
};

}   // namespace Ramulator
