# FastQwenImage

独立的 Qwen-Image-2.1 文生图与图片编辑引擎。C++17 / CUDA 实现，提供命令行、本地网页、HTTP 服务和 FastPlugin 接口。运行时无需 Python、PyTorch 或 FastLLM 源码。模型权重请另行准备。上游版本及授权见 [NOTICE](NOTICE) 和 [THIRD_PARTY.txt](THIRD_PARTY.txt)。

## 直接运行

在 Linux 二进制包解压目录执行。MODEL 指向完整的 Qwen-Image-2.1 权重目录。按空闲情况选卡，`--devices` 使用 CUDA_VISIBLE_DEVICES 映射后的编号。

```bash
export MODEL=/data/models/Qwen-Image-2.1
export CUDA_VISIBLE_DEVICES=4
bin/fastqwenimage --model "$MODEL" --port 8008 --output ./results
```

打开 [本机工作台](http://127.0.0.1:8008/demo)。远程运行时可以用 SSH 转发 8008 端口。共享主机请加 `--api-key-file /absolute/path/to/key` 并限制文件权限，客户端使用 Bearer 认证。默认监听回环地址。服务支持 `GET /health`、`/v1/models`、`/v1/plugin` 和 `/openapi.json`。

只需生成文件时可以直接用 CLI。先退出同卡上的常驻服务。

```bash
bin/fastqwenimage-generate --model "$MODEL" --seed 218 \
  --width 1024 --height 1024 --steps 40 --output camera.png \
  --prompt 'A mint green instant camera on a peach background, studio light.'
bin/fastqwenimage-generate --model "$MODEL" --image camera.png --seed 222 \
  --width 1024 --height 1024 --steps 40 --output coral.png \
  --prompt 'Change only the green camera body to coral red.'
CUDA_VISIBLE_DEVICES=2,3 bin/fastqwenimage-generate --model "$MODEL" --devices 0,1 \
  --image camera.png --image coral.png --seed 892 --steps 40 \
  --width 1152 --height 768 --output pair.png \
  --prompt 'Show both cameras side by side on a pale cream plinth, mint on the left, coral on the right.'
```

## 服务接口

- `POST /v1/images/generations` 接受 JSON。默认 1024×1024、40 步，每个请求一张图。
- `POST /v1/images/edits` 接受 multipart，传入 `prompt` 及一个 `image` 或多个 `image[]` PNG。原生接口最多 10 张，参考图总像素上限 16,777,216。请求体上限 20 MiB。
- `POST /v1/images/jobs` 提交异步生成或编辑任务。用 `GET /v1/images/jobs/{id}` 查询，成功后 GET 同路径下的 `/content` 下载 PNG，取消用 POST 同路径下的 `/cancel`。
- HTTP 宽高各为 64 至 2048 的 32 倍数，步数为 2 至 100。详见 [OpenAPI](tools/qwen_image/openapi.json)。
- FastPlugin 可用 `--image-engine fastqwenimage` 托管进程，或配置已有服务。工具名为 `image_generate` 和 `image_edit`。当前 Agent 编辑工具一次接收一张授权附件，多图请用原生接口。

## 从源码构建

Linux、CMake 3.24+、Ninja、C++17、CUDA Toolkit、cuBLAS。建议安装 NCCL 开发包用于多卡，以及 zlib 开发包。CUTLASS 等构建依赖已随源码提供。

```bash
cmake -S . -B build -G Ninja -DCMAKE_CUDA_ARCHITECTURES=120 -DFQI_SM120=ON -DFQI_NATIVE=ON
cmake --build build -j12
CUDA_VISIBLE_DEVICES=2,3 ctest --test-dir build --output-on-failure
cmake --install build --prefix "$PWD/install"
```

上面是 RTX PRO 5000 Blackwell 的实测配置。换架构时用对应的 CUDA 架构号，关闭 `FQI_SM120`，跨 CPU 分发也需关闭 `FQI_NATIVE`。本次实测使用 BF16 主干。INT8、FP8 和 GGUF 路径为实验功能，算子测试不能代表整模型精度。

用已启动的服务和一张 PNG 检查 HTTP，或关闭服务后与独立构建的 FastLLM Qwen Image 服务器做同卡串行对照。对照脚本会创建一个新目录，检查首张、三张热跑和一次编辑的完整 PNG 哈希。

```bash
python3 test/qwen_image/test_http.py --url http://127.0.0.1:8008 --image camera.png
python3 test/compare.py --reference "$FASTLLM_IMAGE_SERVER" \
  --binary "$PWD/install/bin/fastqwenimage" --model "$MODEL" --output compare-run
```

## GPU 架构与验证

使用 CUDA 12.8 与 Ninja 可以在同一个 Linux 构建里包含六种架构的机器码。只需部署一款卡时，传入单个架构号即可。CUDA 13 工具链不再生成 SM70 机器码。

```bash
cmake -S . -B build-multi -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES='70-real;75-real;80-real;86-real;89-real;120-real'
cmake --build build-multi -j8
CUDA_VISIBLE_DEVICES=0,1 ctest --test-dir build-multi --output-on-failure
cmake --install build-multi --prefix "$PWD/dist"
```

- SM70/75 跑原始 BF16 权重时保留存储格式，矩阵乘采用带缩放的 FP16 和 FP32 累加，注意力按块计算。输出和 SM80+ 的原生 BF16 路径可能有数值差异。
- SM80/86/89/120 保留原生 BF16 路径。六架构覆盖指的是原始权重，不承诺所有量化格式。多卡需要匹配的 NCCL 库。换卡数可能改变浮点归约顺序。
- 双卡 P2P 可用时，BF16 投影的归约可以与门控残差合并。两张 SM120 处理 1024×1024 图像时，缓存前缀后的 4096 行投影按 1024 行分块，将下一块的矩阵乘与上一块的通信重叠。首轮带前缀的投影保留整块计算，避免改变尾块舍入。四卡沿用原有归约。
- `-DFASTDIT_TEST_LEGACY=ON` 只用于在新卡验证兼容算子，不模拟旧卡的速度、显存和驱动。部署时保持关闭。生成包的编译参数记录在 `share/fastqwenimage/BUILD.txt`。
- 架构兼容不代表显存足够。启动前要分别核对 GPU 显存、主机内存和权重大小。本文性能数据来自 SM120，其他架构需要真机复测。

通过 `--devices 0,1` 启用张量并行。GPU 0 还负责文本等工作，显存占用会高于其他卡。RTX PRO 5000 72 GB、1024²、40 步热跑中位数为单卡 12.41 秒，双卡 8.47 秒，四卡 7.06 秒。
