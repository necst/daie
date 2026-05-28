set SynModuleInfo {
  {SRCNAME clock_counter_Pipeline_count_loop MODELNAME clock_counter_Pipeline_count_loop RTLNAME clock_counter_clock_counter_Pipeline_count_loop
    SUBMODULES {
      {MODELNAME clock_counter_flow_control_loop_pipe_sequential_init RTLNAME clock_counter_flow_control_loop_pipe_sequential_init BINDTYPE interface TYPE internal_upc_flow_control INSTNAME clock_counter_flow_control_loop_pipe_sequential_init_U}
    }
  }
  {SRCNAME clock_counter MODELNAME clock_counter RTLNAME clock_counter IS_TOP 1
    SUBMODULES {
      {MODELNAME clock_counter_gmem0_m_axi RTLNAME clock_counter_gmem0_m_axi BINDTYPE interface TYPE adapter IMPL m_axi}
      {MODELNAME clock_counter_control_s_axi RTLNAME clock_counter_control_s_axi BINDTYPE interface TYPE interface_s_axilite}
      {MODELNAME clock_counter_regslice_both RTLNAME clock_counter_regslice_both BINDTYPE interface TYPE interface_regslice INSTNAME clock_counter_regslice_both_U}
    }
  }
}
