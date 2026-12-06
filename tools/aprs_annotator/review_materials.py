"""Export static visual review sheets for panoramas blocked by automatic leveling."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from memory.projection import erp_to_perspective
from .leveling import read_rotation, rotate_erp
from .session import write_json


def guides(rgb):
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for x in (w // 4, w // 2, 3 * w // 4):
        draw.line((x, 0, x, h), fill=(255, 200, 0), width=1)
    draw.line((0, h // 2, w, h // 2), fill=(255, 200, 0), width=1)
    return image


def generate(output):
    summary = json.loads((output / 'summary.json').read_text(encoding='utf-8'))
    destination = output / 'review'
    destination.mkdir(exist_ok=True)
    instructions = [
        '# 水平校正人工检查材料',
        '',
        '以下均为待审核候选，未获批准，也未用于生成训练样本。',
        '每个目录的 panorama_before_after.jpg：上方原图，下方候选校正，均为缩略预览。',
        'perspective_comparison.jpg：左列原图透视，右列候选校正后的透视；每行标注 yaw。',
        '黄色竖线和水平中心线只是固定参照线，不是算法检测结果。',
        '',
        '检查右列中门框、立柱、墙角等真实竖直结构是否与黄色竖线平行，',
        '并在多个不同方向交叉确认。不要只根据桌沿、斜梁或 ERP 中弯曲的边缘判断。',
        '左右列使用相同相机 yaw/pitch，旋转后画面位置会变化，这是正常现象。',
        '如果右列各方向仍有明显倾斜，或缺乏可判断的结构，请保留待审核状态。',
        '需要修改时应重新估计该图旋转，不能直接套用其他图片的角度。',
        '',
        'decision.json 仅为人工记录表：decision 填 pending / accept / reject，notes 填原因。',
        '修改此表不会自动批准图片或触发 API；本命令只生成检查材料。',
        '这里的图像最长边限制为 2048，原始高清全景图保持不变。',
        '',
    ]
    for item in summary['images']:
        if item['status'] != 'review':
            continue
        key = item['sha256']
        folder = destination / key
        folder.mkdir(exist_ok=True)
        report_path = output / 'panoramas' / key / 'leveling.json'
        report = json.loads(report_path.read_text(encoding='utf-8'))
        with Image.open(item['source']) as image:
            image = image.convert('RGB')
            image.thumbnail((2048, 1024), Image.Resampling.LANCZOS)
            before = np.array(image)
        if 'old_to_leveled_rotation_matrix' not in report:
            instructions.append(f"- {item['source']}：无候选矩阵，需重新估计。")
            continue
        matrix = read_rotation(report_path, key)
        after = rotate_erp(before, matrix)
        w, h = image.size
        erp_sheet = Image.new('RGB', (w, 2 * (h + 32)), '#202020')
        draw = ImageDraw.Draw(erp_sheet)
        for row, (pixels, label) in enumerate(((before, 'ORIGINAL'), (after, 'CANDIDATE - NOT APPROVED'))):
            y = row * (h + 32)
            draw.text((12, y + 8), label, fill='white')
            erp_sheet.paste(Image.fromarray(pixels), (0, y + 32))
        erp_sheet.save(folder / 'panorama_before_after.jpg', quality=92)
        sheet = Image.new('RGB', (1280, 8 * 512), '#202020')
        draw = ImageDraw.Draw(sheet)
        for row, yaw in enumerate(range(-180, 180, 45)):
            y = row * 512
            for col, (pixels, label) in enumerate(((before, 'ORIGINAL'), (after, 'CANDIDATE'))):
                rgb, _, _ = erp_to_perspective(pixels, yaw, 0, 640, 480, 90, 73.74)
                draw.text((col * 640 + 12, y + 8), f'{label} | yaw={yaw} pitch=0', fill='white')
                sheet.paste(guides(rgb), (col * 640, y + 32))
        sheet.save(folder / 'perspective_comparison.jpg', quality=92)
        write_json(folder / 'estimate.json', report)
        if not (folder / 'decision.json').exists():
            write_json(folder / 'decision.json', {'source':item['source'], 'sha256':key,
                                                'decision':'pending', 'notes':''})
        instructions.extend([
            f"## {Path(item['source']).name}", '',
            f"偏差 {report['tilt_deg']:.2f}°；线段共识 {report['confidence']:.1%}；"
            f"内点 {report['inlier_count']}/{report['line_count']}；"
            f"中位残差 {report['residual_median_deg']:.3f}°。", '',
            f'目录：{key}', '',
            f'![透视对照]({key}/perspective_comparison.jpg)', '',
        ])
        print(f"{Path(item['source']).name}: {folder}", flush=True)
    (destination / 'README.md').write_text('\n'.join(instructions), encoding='utf-8')
    return destination


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='已有数据集输出目录')
    args = parser.parse_args()
    Image.MAX_IMAGE_PIXELS = None
    print(generate(args.output.resolve()) / 'README.md')


if __name__ == '__main__':
    main()
