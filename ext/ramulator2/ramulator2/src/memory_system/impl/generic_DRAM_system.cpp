#include "memory_system/memory_system.h"
#include "translation/translation.h"
#include "dram_controller/controller.h"
#include "addr_mapper/addr_mapper.h"
#include "dram/dram.h"

namespace Ramulator {

class GenericDRAMSystem final : public IMemorySystem, public Implementation {
  RAMULATOR_REGISTER_IMPLEMENTATION(IMemorySystem, GenericDRAMSystem, "GenericDRAM", "A generic DRAM-based memory system.");

  protected:
    Clk_t m_clk = 0;
    IDRAM*  m_dram;
    IAddrMapper*  m_addr_mapper;
    std::vector<IDRAMController*> m_controllers;
    int m_controller_addr_idx = 0;
    int m_bank_addr_idx = -1;
    int m_banks_per_channel = 1;
    bool m_fanout_by_bank = false;

  public:
    int s_num_read_requests = 0;
    int s_num_write_requests = 0;
    int s_num_other_requests = 0;


  public:
    void init() override { 
      // Create device (a top-level node wrapping all channel nodes)
      m_dram = create_child_ifce<IDRAM>();
      m_addr_mapper = create_child_ifce<IAddrMapper>();

      int num_channels = m_dram->get_level_size("channel");
      if (num_channels > 0) {
        m_controller_addr_idx = m_dram->m_levels("channel");
      } else {
        num_channels = m_dram->get_level_size("bank");
        if (num_channels > 0) {
          m_controller_addr_idx = m_dram->m_levels("bank");
        }
      }

      if (num_channels <= 0) {
        throw std::runtime_error("Failed to determine controller fanout level (channel/bank) for DRAM model.");
      }

      std::string controller_level =
        param<std::string>("controller_level").default_val("channel");
      if (controller_level == "bank") {
        if (m_dram->get_level_size("channel") <= 0 ||
            m_dram->get_level_size("bank") <= 0) {
          throw std::runtime_error("Bank-level controller fanout requires channel and bank levels.");
        }
        m_fanout_by_bank = true;
        m_bank_addr_idx = m_dram->m_levels("bank");
        m_banks_per_channel = m_dram->get_level_size("bank");
      } else if (controller_level != "channel") {
        throw std::runtime_error("controller_level must be channel or bank.");
      }

      // Create memory controllers
      int controller_id = 0;
      for (int channel = 0; channel < num_channels; channel++) {
        int bank_count = m_fanout_by_bank ? m_banks_per_channel : 1;
        for (int bank = 0; bank < bank_count; bank++) {
          IDRAMController* controller = create_child_ifce<IDRAMController>();
          controller->m_impl->set_id(
            m_fanout_by_bank
              ? fmt::format("Channel {} Bank {}", channel, bank)
              : fmt::format("Channel {}", channel));
          controller->m_controller_id = controller_id++;
          controller->m_channel_id = channel;
          controller->m_bank_id = m_fanout_by_bank ? bank : -1;
          m_controllers.push_back(controller);
        }
      }

      m_clock_ratio = param<uint>("clock_ratio").required();

      register_stat(m_clk).name("memory_system_cycles");
      register_stat(s_num_read_requests).name("total_num_read_requests");
      register_stat(s_num_write_requests).name("total_num_write_requests");
      register_stat(s_num_other_requests).name("total_num_other_requests");
    };

    void setup(IFrontEnd* frontend, IMemorySystem* memory_system) override { }

    bool send(Request req) override {
      m_addr_mapper->apply(req);

      if (m_controller_addr_idx < 0 || m_controller_addr_idx >= static_cast<int>(req.addr_vec.size())) {
        return false;
      }

      int channel_id = req.addr_vec[m_controller_addr_idx];
      int controller_id = channel_id;
      if (m_fanout_by_bank) {
        int bank_id = req.addr_vec[m_bank_addr_idx];
        controller_id = channel_id * m_banks_per_channel + bank_id;
      }
      if (controller_id < 0 || controller_id >= static_cast<int>(m_controllers.size())) {
        return false;
      }

      bool is_success = m_controllers[controller_id]->send(req);

      if (is_success) {
        switch (req.type_id) {
          case Request::Type::Read: {
            s_num_read_requests++;
            break;
          }
          case Request::Type::Write: {
            s_num_write_requests++;
            break;
          }
          default: {
            s_num_other_requests++;
            break;
          }
        }
      }

      return is_success;
    };
    
    void tick() override {
      m_clk++;
      m_dram->tick();
      for (auto controller : m_controllers) {
        controller->tick();
      }
    };

    float get_tCK() override {
      return m_dram->m_timing_vals("tCK_ps") / 1000.0f;
    }

    // const SpecDef& get_supported_requests() override {
    //   return m_dram->m_requests;
    // };
};
  
}   // namespace 

