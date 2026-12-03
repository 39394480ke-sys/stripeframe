# 白框盖边肖像卡工具包

## 打印九张专辑

在 Bambu Studio 中打开 outputs/jay_nine_white_frame/Jay_Nine_P3C_White_Frame.3mf。此文件保留用户已实印的单盘工程，P3C、0.4 mm 喷嘴、64 × 79 mm 原尺寸。按实际装料映射 3 号黑料、4 号白料。第 8 层打印黑条，最后两层白边遮住上下收头。单卡工程在 outputs/jay_white_frame 中，也供生成器读取。

## 把自己的照片做成同款

完整解压，在本目录打开 PowerShell。已有项目环境可以直接使用；新环境可运行以下命令。

```powershell
mamba create -n stripeportrait python=3.12 pip -y
mamba run -n stripeportrait python -m pip install -r requirements-lock.txt
mamba run -n stripeportrait python white_frame_portrait.py "inputs/face.png" --output "my_card"
```

把示例图片路径换成自己的照片。用 Bambu Studio 打开 my_card/Portrait_P3C_White_Frame.3mf 即可切片，white_frame_preview.png 可查看正面。每次使用新的输出目录。可加 --gamma 1.8 调整灰度映射。白框版固定实印尺寸。无需安装 Python 即可打开随包附带的工程。

## 其他模式

stripe_portrait.py 生成基础款的 base.stl、lines.stl、预览和参数，支持倒扣和标定卡。白框仅在 white_frame_portrait.py 输出的 3MF 中。运行 python stripe_portrait.py --help 查看参数。
