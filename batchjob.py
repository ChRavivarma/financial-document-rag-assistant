from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from pathlib import Path
import faiss
from langchain_community.docstore.in_memory import InMemoryDocstore
from langchain_community.vectorstores import FAISS
BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "docs" / "tcs.pdf"

INDEX_PATH = BASE_DIR / "tcs_doc_index"

loader = PyPDFLoader(str(PDF_PATH))
documents = loader.load()


# Convert Documents to Smaller Chunks
text_splitter  = RecursiveCharacterTextSplitter(
       chunk_size=2000,
       chunk_overlap=500,
)

#Let us load chunks
mychunks = text_splitter.split_documents(documents)
print('total chunks :' , len(mychunks))


embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

index = faiss.IndexFlatL2(len(embeddings.embed_query("hello world")))

vector_store = FAISS(
    embedding_function=embeddings,
    index=index,
    docstore=InMemoryDocstore(),
    index_to_docstore_id={},
)


vector_store.add_documents(mychunks)
print('successfully added documents to vector db')

vector_store.save_local(str(INDEX_PATH))
print('successfully saved vector db to local directory')