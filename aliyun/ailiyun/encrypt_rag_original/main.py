from encrypted_retrieval.rag_qa import RAGQA
import os

def main():
    """主程序入口"""
    print("=" * 60)
    print("欢迎使用加密RAG知识库系统")
    print("=" * 60)
    
    # 初始化RAG系统
    rag_qa = RAGQA()
    
    try:
        while True:
            print("\n请选择操作：")
            print("1. 添加PDF文档到知识库")
            print("2. 查询知识库")
            print("3. 退出系统")
            
            choice = input("请输入选项 (1-3): ").strip()
            
            if choice == "1":
                # 添加文档
                file_path = input("请输入PDF文件路径: ").strip()
                if os.path.exists(file_path) and file_path.lower().endswith('.pdf'):
                    rag_qa.add_document(file_path)
                else:
                    print("错误：无效的PDF文件路径")
            
            elif choice == "2":
                # 查询知识库
                query = input("请输入查询内容: ").strip()
                if query:
                    answer = rag_qa.answer_query(query)
                    print("\n" + "=" * 60)
                    print("回答：")
                    print(answer)
                    print("=" * 60)
                else:
                    print("错误：查询内容不能为空")
            
            elif choice == "3":
                # 退出系统
                print("感谢使用，再见！")
                break
            
            else:
                print("错误：无效的选项，请重新输入")
    
    finally:
        # 关闭资源
        rag_qa.close()

if __name__ == "__main__":
    main()
