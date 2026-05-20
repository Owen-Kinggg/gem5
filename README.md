# 3DDRAM simulator

这是用于仿真3DDRAM的仿真器，基于gem5和ramulator2

## 开始
项目根目录提供了当前开发环境导出的 `requirements.txt`
```sh
conda create -n gem5 python=3.10 -y
conda activate gem5
pip install -r requirements.txt
cd gem5
scons build/X86/gem5.opt -j16
```


## ramulator2单独仿真
```sh
cd /ext/ramulator2/ramulator2
./ramulator2 -f ./3ddram_ramulator2.yaml
```
该代码以简单的test_trace.trace为输入，建模3DDRAM的load和store行为

### 3DDRAM单bank带宽测试
测试trace在 `ext/ramulator2/ramulator2/3ddram_rowhit_1m.trace`，包含100万条同bank、同row的读请求：
```sh
cd /home/wangzixuan/gem5/ext/ramulator2/ramulator2
./ramulator2 -f ./3ddram_ramulator2.yaml -p Frontend.path=./3ddram_rowhit_1m.trace
```
看输出里的 `total_num_read_requests` 和 `memory_system_cycles`。当前每个请求传输 `2 * 128 / 8 = 32B`，带宽约为：
```text
BW = total_num_read_requests * 32B / (memory_system_cycles * tCK)
```

### 128x128读延时
单bank 25.6GB/s，读 `128*128*2B=32KiB`。按32B burst合并后是1024次读；row buffer按2KiB建模，所以访问16个row。
```sh
cd /login_home/wangzixuan/gem5/ext/ramulator2/ramulator2
python3 tools/3ddram_matmul_sim.py \
      --m 1 --n 512 --k 512 --no-y-in-dram \
      --bank-bits 4 \
      --row-bits 14 --col-bits 6 \
      --freq-mhz 800 \
      --config ./3ddram_ramulator2.yaml
```
NOTE：这里面的row-bits和col-bits是和gem5/ext/ramulator2/ramulator2/src/dram/impl/3DDRAM.cpp里面的对应：
```
inline static const std::map<std::string, Organization> org_presets = {
  //   name               density   DQ      Ba   Ro      Co
  {"TDDRAM_32MB_1B",    {256,     128,  {1,  1<<14,  1<<7}}},
};
```
由于internal_prefetch_size = 2，所以实际可寻址 column bit 是6 bit

频率和tCK_ps是有关系的
```
inline static const std::map<std::string, std::vector<int>> timing_presets = {
  //   name                    rate  nBL nCL nRCDRD nRCDWR nRP nRAS nRC nWR nRTPS nRTPL nCWL nCCDS nCCDL nRRDS nRRDL nWTRS nWTRL nRTW nFAW nRFC nRFCSB nREFI nREFISB nRREFD tCK_ps
  {"TDDRAM_HBM_25p6GBps",    {1600,   4,  7,   7,     7,    7,  17, 19,  8,   2,    3,   2,   1,    2,    2,    3,    3,    4,    3,   15, 128,  128,   3900,  3900,   8,   1250}},
};
```

### 单bank矩阵乘trace
脚本会为 `m=1,n=1024,k=128`、`2B` 元素生成 `x*w=y` 的访问trace，并调用ramulator2：
```sh
cd /home/wangzixuan/gem5/ext/ramulator2/ramulator2
./tools/3ddram_matmul_sim.py
```
默认假设 `W` 在3DDRAM、`X` 在本地、`Y` 写回3DDRAM；连续落在同一个32B burst的2B元素会合并成一次DRAM请求。输出里的 `latency_ns` 是 `memory_system_cycles * tCK`。

## gem5 + ramulator2联合仿真
修改`my_test/run_ramulator2.py`的路径
```python
system.mem_ctrl.config_path = "/home/wangzixuan/gem5/ext/ramulator2/ramulator2/3ddram_gem5.yaml"  
```

在根目录下，执行
```sh
./build/X86/gem5.opt   --debug-file=trace.out   --debug-flags=CommMonitor,Exec   my_test/run_ramulator2.py
```
输出trace会在`my_test`文件夹

该代码仿真了一个单核的X86CPU，在主板上只留下了3DDRAM的接口，没有Cache,SRAM,NOC。运行了一个add加法程序

## TODO

* 片上网络仿真，可用gem5的多核仿真，也可以加booksim
