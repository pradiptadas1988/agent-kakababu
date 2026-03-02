import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from langchain_openai import OpenAIEmbeddings

load_dotenv()

if __name__ == "__main__":
    print("Ingesting...!!!")

    # loader = TextLoader("/Users/doss/Documents/GenAI/agent-kakababu/mediumblog1.txt")
    loader = TextLoader("/Users/doss/Documents/GenAI/agent-kakababu/ai-doc.txt")
    document = loader.load()

    print("Document loading completed...")
    
    print("Splitting doc...")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    texts = text_splitter.split_documents(document)
    print(f"chunk count {len(texts)} created")

    embedding = OpenAIEmbeddings(openai_api_key=os.environ['OPENAI_API_KEY'])

    PineconeVectorStore.from_documents(texts, embedding, index_name=os.environ['INDEX_NAME'])
    print("finsh...")
