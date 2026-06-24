import urllib.request
import urllib.parse
import os
import sys

def test_svc_urllib(source_path, target_path, output_path="converted.wav",
                    steps=30, length_adj=1.0, cfg_rate=0.7,
                    auto_f0=False, shift=0, api_url="http://10.93.64.30:8000/convert"):
    # 检查输入文件
    if not os.path.exists(source_path):
        print(f"错误：源文件不存在 - {source_path}")
        return
    if not os.path.exists(target_path):
        print(f"错误：目标文件不存在 - {target_path}")
        return

    # 将输出路径转为绝对路径
    abs_output = os.path.abspath(output_path)
    output_dir = os.path.dirname(abs_output)
    if not os.path.exists(output_dir):
        print(f"错误：输出目录不存在 - {output_dir}")
        return
    if not os.access(output_dir, os.W_OK):
        print(f"错误：输出目录不可写 - {output_dir}")
        return
    print(f"输出文件将保存至: {abs_output}")

    # 读取文件内容
    with open(source_path, "rb") as src:
        source_data = src.read()
    with open(target_path, "rb") as tgt:
        target_data = tgt.read()

    # 构造 multipart/form-data
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    CRLF = "\r\n"

    def make_part(name, filename, data, content_type):
        part = f"--{boundary}{CRLF}"
        part += f'Content-Disposition: form-data; name="{name}"; filename="{filename}"{CRLF}'
        part += f"Content-Type: {content_type}{CRLF}{CRLF}"
        return part.encode() + data + CRLF.encode()

    def make_field(name, value):
        part = f"--{boundary}{CRLF}"
        part += f'Content-Disposition: form-data; name="{name}"{CRLF}{CRLF}'
        part += str(value) + CRLF
        return part.encode()

    body = bytearray()
    body.extend(make_part("source_file", os.path.basename(source_path), source_data, "audio/wav"))
    body.extend(make_part("target_file", os.path.basename(target_path), target_data, "audio/wav"))
    body.extend(make_field("diffusion_steps", steps))
    body.extend(make_field("length_adjust", length_adj))
    body.extend(make_field("inference_cfg_rate", cfg_rate))
    body.extend(make_field("auto_f0_adjust", "true" if auto_f0 else "false"))
    body.extend(make_field("semi_tone_shift", shift))
    body.extend(f"--{boundary}--{CRLF}".encode())

    headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Content-Length": str(len(body))
    }

    req = urllib.request.Request(api_url, data=bytes(body), headers=headers, method="POST")
    try:
        print("发送请求中...")
        with urllib.request.urlopen(req, timeout=600) as response:
            print(f"响应状态码: {response.status}")
            # 读取所有数据
            data = response.read()
            if response.status == 200:
                with open(abs_output, "wb") as f:
                    f.write(data)
                print(f"转换成功！文件已保存: {abs_output} (大小: {len(data)} 字节)")
            else:
                print(f"错误 {response.status}: {data.decode()}")
    except urllib.error.HTTPError as e:
        print(f"HTTP 错误: {e.code} - {e.reason}")
        print(e.read().decode())
    except Exception as e:
        print(f"请求失败: {e}")

if __name__ == "__main__":
    # 示例调用（请根据实际情况修改文件路径）
    sourceFileName = "zly_wdm_1min"
    targetFileName = "SYZ"
    test_svc_urllib(
        source_path=f"./testData/{sourceFileName}.wav",
        target_path=f"./testData/{targetFileName}.wav",
        output_path=f"./{sourceFileName}_{targetFileName}1.wav",   # 可修改为 /tmp/converted.wav 测试
        steps=50, length_adj=1.0, cfg_rate=0.7,
        auto_f0=True, shift=0,
        api_url = "http://117.50.34.186:8116/convert"
    )
    # git clone https://github.com/Plachtaa/seed-vc.git
    # nohup python -u svc_api.py >svc.log 2>&1 &
    # tail -f svc.log