# R4 可选 GPU 推理

双击项目根目录下的 `start_gpu.bat` 可启用 GPU 加速。工作室底栏显示实际运行设备，驱动不可用或计算失败时会回退到 CPU。默认的 `start.bat` 使用 CPU。

`kernels.cu` 是计算内核源码，`kernels.ptx.zlib` 是压缩的 PTX 程序，不含模型权重。`backend.py` 调用 NVIDIA 驱动。独立模型进程加载前会核对 Python 文件和 PTX 的 SHA-256。使用预编译程序无需安装 CUDA 编译器。

安装获准使用的 R4 独立模型后，在项目根目录用以下命令比较 GPU 与 CPU 的计算结果，再用合成样例检查试写。

```powershell
.\shared_models\IM-S1-R4\runtime\python.exe -B -I -X utf8 r4_cuda\check_kernels.py
.\.venv\Scripts\python.exe -m tests.verify_models --gpu
```

维护者可在 CUDA 12.8 SDK 环境下设置 `CUDA_PATH`，使用 `python r4_cuda/build.py` 从源码重新生成 PTX。审阅改动后，核对并更新 [R4 工作进程](../handwriting/render/ink_r4_worker.py) 的 `GPU_CODE`、`GPU_PTX`，重新运行上述检查。设置 `R4_GPU_TEST=1` 可在单元测试中启用真实设备回退和一致性测试。
