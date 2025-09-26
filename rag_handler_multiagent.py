# rag_handler_multiagent.py (CORRIGIDO - Sem import config)
import os
import glob
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import ( # Usando community
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
    UnstructuredPowerPointLoader,
    UnstructuredExcelLoader
)

# --- Constantes e Configurações (Movidas de 'config') ---
VECTOR_STORE_BASE_PATH = "./vector_stores" # Salvar no diretório atual do Colab
KNOWLEDGE_BASE_PATH = "./knowledge_base" # Diretório onde as pastas dos agentes estarão no Colab
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
# Mapeamento de tipos de agente para diretórios (ajustado para Colab)
AGENT_KNOWLEDGE_PATHS = {
    "dfd": os.path.join(KNOWLEDGE_BASE_PATH, "dfd"),
    "tr": os.path.join(KNOWLEDGE_BASE_PATH, "tr"),
    "etp": os.path.join(KNOWLEDGE_BASE_PATH, "etp"),
    "pesquisa_preco": os.path.join(KNOWLEDGE_BASE_PATH, "pesquisa_preco"),
    "mapa_risco": os.path.join(KNOWLEDGE_BASE_PATH, "mapa_risco"), # Adicionado Mapa de Risco
    "common": os.path.join(KNOWLEDGE_BASE_PATH, "common")
}
# Tipos de arquivos suportados e seus loaders
SUPPORTED_EXTENSIONS = {
    ".txt": TextLoader,
    ".pdf": PyPDFLoader,
    ".docx": Docx2txtLoader,
    ".pptx": UnstructuredPowerPointLoader,
    ".xlsx": UnstructuredExcelLoader,
    ".xls": UnstructuredExcelLoader
}
# -------------------------------------------------------

def load_documents_from_path(path):
    """Carrega documentos de um diretório específico, suportando várias extensões."""
    documents = []
    print(f"  Procurando documentos em: {path}")
    if not os.path.isdir(path):
        print(f"  Aviso: Diretório não encontrado: {path}")
        return documents

    for ext, LoaderClass in SUPPORTED_EXTENSIONS.items():
        search_pattern = os.path.join(path, f"**/*{ext}")
        print(f"  Procurando por arquivos: {search_pattern}")
        try:
            # Usando recursive=True para buscar em subdiretórios
            for file_path in glob.glob(search_pattern, recursive=True):
                print(f"    Carregando: {file_path}")
                try:
                    loader = LoaderClass(file_path)
                    documents.extend(loader.load())
                    print(f"      Documento carregado com sucesso.")
                except Exception as e:
                    print(f"      Erro ao carregar {file_path} com {LoaderClass.__name__}: {e}")
        except Exception as e:
            print(f"  Erro ao buscar arquivos {ext}: {e}")
            
    print(f"  Total de documentos carregados de {path}: {len(documents)}")
    return documents

def create_vector_store_for_agent(agent_type, force_recreate=False):
    """Cria ou carrega um vector store FAISS para um tipo de agente específico."""
    print(f"\n=== Criando vector store para agente {agent_type} ===")
    vector_store_path = os.path.join(VECTOR_STORE_BASE_PATH, agent_type)
    index_path = os.path.join(vector_store_path, "index.faiss")
    
    # Verifica se o diretório base existe, senão cria
    if not os.path.exists(VECTOR_STORE_BASE_PATH):
        os.makedirs(VECTOR_STORE_BASE_PATH)
        print(f"Diretório base criado: {VECTOR_STORE_BASE_PATH}")

    # Verifica se o diretório do agente existe, senão cria
    if not os.path.exists(vector_store_path):
        os.makedirs(vector_store_path)
        print(f"Diretório do agente criado: {vector_store_path}")

    # Tenta carregar se existir e não for forçado a recriar
    if os.path.exists(index_path) and not force_recreate:
        try:
            embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
            vector_store = FAISS.load_local(vector_store_path, embeddings, allow_dangerous_deserialization=True)
            print(f"Vector store carregado de {vector_store_path}")
            return vector_store
        except Exception as e:
            print(f"Erro ao carregar vector store existente em {vector_store_path}: {e}. Tentando recriar...")
            force_recreate = True # Força recriação se o carregamento falhar

    # Se não existe, precisa ser recriado ou falhou ao carregar
    print(f"Criando novo vector store para {agent_type}...")
    knowledge_path = AGENT_KNOWLEDGE_PATHS.get(agent_type)
    if not knowledge_path:
        print(f"Erro: Tipo de agente '{agent_type}' não reconhecido no mapeamento AGENT_KNOWLEDGE_PATHS.")
        return None

    # Carregar documentos do diretório específico do agente
    documents = load_documents_from_path(knowledge_path)
    
    # Carregar documentos comuns (se não for o próprio agente 'common')
    if agent_type != "common":
        common_path = AGENT_KNOWLEDGE_PATHS.get("common")
        if common_path:
            print(f"  Adicionando documentos comuns de: {common_path}")
            documents.extend(load_documents_from_path(common_path))
        else:
             print("  Aviso: Diretório de documentos comuns não definido.")

    if not documents:
        print(f"Nenhum documento encontrado para criar o vector store do agente {agent_type}.")
        print(f"Verifique se há arquivos nos diretórios: {knowledge_path} e {AGENT_KNOWLEDGE_PATHS.get('common', 'N/A')}")
        return None

    # Dividir documentos em chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    texts = text_splitter.split_documents(documents)
    print(f"Documentos divididos em {len(texts)} chunks.")

    # Criar embeddings e vector store
    try:
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
        vector_store = FAISS.from_documents(texts, embeddings)
        vector_store.save_local(vector_store_path)
        print(f"Novo vector store criado e salvo em {vector_store_path}")
        return vector_store
    except Exception as e:
        print(f"Erro ao criar embeddings ou vector store para {agent_type}: {e}")
        return None

def get_retriever_for_agent(agent_type, vector_store):
    """Obtém um retriever a partir de um vector store."""
    if vector_store:
        return vector_store.as_retriever()
    else:
        print(f"Vector store para {agent_type} não está disponível. Retriever não pode ser criado.")
        return None

# Função principal para configurar todos os retrievers (usada no notebook)
def setup_all_retrievers(force_recreate=False):
    """Cria/carrega vector stores e retorna um dicionário de retrievers para todos os agentes."""
    retrievers = {}
    # Garante que o diretório base do knowledge base exista
    if not os.path.exists(KNOWLEDGE_BASE_PATH):
        os.makedirs(KNOWLEDGE_BASE_PATH)
        print(f"Diretório base da knowledge base criado: {KNOWLEDGE_BASE_PATH}")
        # Cria subdiretórios para cada agente para facilitar upload no Colab
        for agent_dir in AGENT_KNOWLEDGE_PATHS.values():
             if not os.path.exists(agent_dir):
                  os.makedirs(agent_dir)
                  print(f"  Criado diretório: {agent_dir}")

    # Itera sobre os tipos de agente definidos no mapeamento
    for agent_type in AGENT_KNOWLEDGE_PATHS.keys():
        print(f"\n=== Processando vector store para agente {agent_type} ===")
        vector_store = create_vector_store_for_agent(agent_type, force_recreate)
        if vector_store:
            retrievers[agent_type] = get_retriever_for_agent(agent_type, vector_store)
        else:
            print(f"Falha ao criar/carregar vector store para {agent_type}. O retriever não estará disponível.")
            retrievers[agent_type] = None # Garante que a chave exista, mas com valor None
            
    return retrievers

