#!/usr/bin/env python3
"""
VP-RAG Sentinel HTML Merger
合并原始HTML和API集成JavaScript
"""

import os

def merge_html():
    # 文件路径（基于项目根目录）
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(base_dir)
    original_html = os.path.join(parent_dir, 'vp-rag-sentinel (1).html')
    api_js = os.path.join(base_dir, 'vp_rag_api.js')
    output_html = os.path.join(base_dir, 'vp_rag_sentinel_full.html')

    # 读取原始HTML
    print("读取原始HTML文件...")
    with open(original_html, 'r', encoding='utf-8') as f:
        html_content = f.read()

    # 检查是否已有API引用
    if 'vp_rag_api.js' in html_content:
        print("⚠️  原始HTML已包含API引用")
        response = input("是否继续？(y/n): ")
        if response.lower() != 'y':
            print("取消操作")
            return

    # 读取API JavaScript
    print("读取API JavaScript文件...")
    with open(api_js, 'r', encoding='utf-8') as f:
        api_js_content = f.read()

    # 移除</body>标签前的任何现有脚本
    html_content = html_content.replace(
        '<script>\n// ============================================================\n// VP-RAG Sentinel - API Integration JavaScript\n// ============================================================\n</script>',
        ''
    )

    # 在</body>标签前插入新的JavaScript
    new_script = f'\n<script>\n{api_js_content}\n</script>\n'

    # 找到</body>标签位置
    body_close_pos = html_content.rfind('</body>')
    if body_close_pos == -1:
        print("❌ 未找到 </body> 标签")
        return

    # 插入JavaScript
    merged_content = (
        html_content[:body_close_pos] +
        new_script +
        html_content[body_close_pos:]
    )

    # 保存合并后的文件
    print(f"保存合并后的文件到: {output_html}")
    with open(output_html, 'w', encoding='utf-8') as f:
        f.write(merged_content)

    print("✅ 合并完成！")
    print(f"📁 输出文件: {output_html}")

    # 显示文件大小
    original_size = os.path.getsize(original_html)
    output_size = os.path.getsize(output_html)
    print(f"📊 原始大小: {original_size:,} bytes")
    print(f"📊 合并后大小: {output_size:,} bytes")
    print(f"📊 增加: +{output_size - original_size:,} bytes")

if __name__ == '__main__':
    merge_html()
