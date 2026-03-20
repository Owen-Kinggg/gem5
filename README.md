# 3DDRAM simulator

这是用于仿真3DDRAM的仿真器，基于gem5和ramulator2

## 开始
项目根目录提供了当前开发环境导出的 `requirements.txt`
```sh
conda create -n gem5 python=3.10 -y
conda activate gem5
pip install -r requirements.txt
```


## ramulator2单独仿真
```sh
cd /ext/ramulator2/ramulator2
./ramulator2 -f ./3ddram_ramulator2.yaml
```
该代码以简单的test_trace.trace为输入，建模3DDRAM的load和store行为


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

* 填上3DDRAM的时序参数
* 检测3DDRAM的可用带宽，使用ramulator2自带的检测脚本
* 片上网络仿真，可用gem5的多核仿真，也可以加booksim



