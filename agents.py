# agents.py (v3)
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain # <<< REMOVA ESTA LINHA OU COMENTE
from langchain_google_genai import ChatGoogleGenerativeAI
import os

try:
    llm = ChatGoogleGenerativeAI(
        model="gemini-1.5-flash-latest",
        temperature=1.5,  # Alta criatividade conforme testado no Google Studio
        top_p=0.95,  # Alta diversidade conforme testado no Google Studio
        max_output_tokens=65536  # Valor usado no Studio para respostas longas

class SpecialistAgent:
    def __init__(self, agent_type, retriever):
        self.agent_type = agent_type
        self.retriever = retriever
        if llm is None:
             raise ValueError("Modelo LLM não foi inicializado corretamente.")
        self.setup_prompts()
        self.setup_chains()

    def setup_prompts(self):
        self.collection_prompt = None
        self.document_generation_prompt = None
        pass

    def setup_chains(self):
        # Implementação padrão (pode ser sobrescrita por subclasses)
        # Se você não sobrescreve setup_chains nas subclasses, esta é a que é usada.
        # Por simplicidade, LLMChain aqui é substituído pela nova sintaxe.
        if llm:
            
            self.collection_chain = self.collection_prompt | llm
            
            self.generation_chain = self.document_generation_prompt | llm
        else:
            self.collection_chain = None
            self.generation_chain = None

    def process_query(self, query, chat_history=None):
        if not self.collection_chain:
             return f"Erro: Collection chain não inicializada para agente {self.agent_type}."
        if chat_history is None:
            chat_history = []
        
        context = "Nenhum contexto de RAG disponível (retriever não inicializado)." 
        if self.retriever:
            try:
                docs = self.retriever.get_relevant_documents(query)
                context = "\n\n".join([doc.page_content for doc in docs]) if docs else "Nenhum contexto relevante encontrado na base de conhecimento."
            except Exception as e:
                context = f"Erro ao buscar contexto do retriever: {e}"
        
        try:
            
            response = self.collection_chain.invoke( # Usar .invoke() no lugar de .run()
                {
                    "chat_history": "\n".join([f"{msg['role']}: {msg['content']}" for msg in chat_history]),
                    "input": query,
                    "context": context
                }
            )
        except Exception as e:
            response = f"Erro ao executar collection_chain: {e}"
        
        return response

    def generate_document(self, dados_coletados, conciso=True):
        return "Funcionalidade de geração de documento não implementada para este agente."

# --- Agente DFD --- 
class DFDAgent(SpecialistAgent):
    def setup_prompts(self):
        self.collection_prompt = PromptTemplate(
            input_variables=["chat_history", "input", "context"],
            template="""Você é um especialista em Documentos de Formalização de Demanda (DFD) para contratações públicas.\n\nHistórico da conversa:\n{chat_history}\n\nPergunta ou informação do usuário:\n{input}\n\nContexto relevante da Lei 14.133 e modelos de DFD:\n{context}\n\nPor favor, ajude o usuário a elaborar um DFD de alta qualidade, seguindo a Lei 14.133/2021.\nFaça perguntas específicas sobre a unidade requisitante, justificativa da demanda, descrição do objeto sugerido, \nquantidade estimada e valor estimado total.\n\nResponda em linguagem natural, analisando as informações e raciocinando sobre elas. Seja conciso e direto.\n"""
        )
        self.document_generation_prompt = PromptTemplate(
            input_variables=["dados_coletados_formatados", "contexto_exemplos", "conciso_instrucao"],
            template="""Você é um especialista em Documentos de Formalização de Demanda (DFD) para contratações públicas.\n\nCom base nas informações coletadas e no contexto de exemplos e da Lei 14.133, elabore um rascunho completo e coeso para o DFD.\nUtilize a estrutura padrão de um DFD e preencha as seções com as informações disponíveis.\nOnde informações específicas do usuário ainda são necessárias, utilize marcadores claros como [PREENCHER: <descrição do que preencher>].\n\nDados Coletados:\n{dados_coletados_formatados}\n\nContexto Relevante (Exemplos e Lei):\n{contexto_exemplos}\n\nInstruções Adicionais:\n{conciso_instrucao}\n\nRascunho do Documento de Formalização de Demanda (DFD):\n-----------------------------------------------------\n1. IDENTIFICAÇÃO DA UNIDADE REQUISITANTE\n   Unidade/Setor: [PREENCHER: Nome da Unidade/Setor Requisitante]\n   Responsável pela Demanda: [PREENCHER: Nome do Responsável]\n\n2. JUSTIFICATIVA DA NECESSIDADE DA CONTRATAÇÃO\n   {dados_coletados_formatados}\n   [PREENCHER: Detalhar a justificativa da necessidade, vinculando-a ao planejamento estratégico, se aplicável, e explicando por que esta contratação é a melhor solução.]\n\n3. DESCRIÇÃO SUCINTA DO OBJETO\n   [PREENCHER: Descrever o bem ou serviço de forma sucinta, conforme coletado. Ex: Aquisição de 50 notebooks.]\n\n4. QUANTIDADE A SER CONTRATADA (se aplicável)\n   Quantidade Estimada: [PREENCHER: Indicar a quantidade estimada, se aplicável, e como foi calculada.]\n\n5. ESTIMATIVA PRELIMINAR DO VALOR DA CONTRATAÇÃO\n   Valor Estimado Total: [PREENCHER: Indicar o valor estimado total, se disponível, ou mencionar que será detalhado na pesquisa de preços.]\n\n6. INDICAÇÃO DA DATA PREVISTA PARA CONCLUSÃO DA CONTRATAÇÃO\n   Data Prevista: [PREENCHER: Data ou prazo previsto para a contratação estar concluída.]\n\n7. DECLARAÇÃO DE VIABILIDADE (ou não) DA CONTRATAÇÃO\n   [PREENCHER: Declarar se a contratação é considerada viável pela unidade requisitante, considerando os aspectos técnicos e orçamentários preliminares.]\n-----------------------------------------------------\n"""
        )

    def setup_chains(self):
        if llm:
            
            self.collection_chain = self.collection_prompt | llm
            
            self.generation_chain = self.document_generation_prompt | llm
        else:
            self.collection_chain = None
            self.generation_chain = None

    def generate_document(self, dados_coletados, conciso=True):
        if not self.generation_chain:
             return "Erro: Generation chain não inicializada."
        dados_formatados = "\n".join([f"- {k}: {v}" for k, v in dados_coletados.items()])
        conciso_instrucao = "Mantenha o texto conciso." if conciso else "Seja detalhado."
        contexto_exemplos = "Sem contexto de RAG disponível."
        if self.retriever:
             try:
                 docs = self.retriever.get_relevant_documents("Estrutura DFD Lei 14.133")
                 contexto_exemplos = "\n\n".join([doc.page_content for doc in docs]) if docs else "Nenhum contexto relevante encontrado."
             except Exception as e:
                 contexto_exemplos = f"Erro ao buscar contexto do retriever: {e}"
        try:
            
            document_text = self.generation_chain.invoke( # Usar .invoke() no lugar de .run()
                {
                    "dados_coletados_formatados": dados_formatados,
                    "contexto_exemplos": contexto_exemplos,
                    "conciso_instrucao": conciso_instrucao
                }
            )
        except Exception as e:
            document_text = f"Erro generation_chain: {e}"
        return document_text

# --- Agente TR --- (Ainda sem generate_document)
class TRAgent(SpecialistAgent):
    def setup_prompts(self):
        self.collection_prompt = PromptTemplate(
             input_variables=["chat_history", "input", "context"],
             template="""Você é um especialista em Termos de Referência (TR) para contratações públicas.\n\nHistórico da conversa:\n{chat_history}\n\nPergunta ou informação do usuário:\n{input}\n\nContexto relevante da Lei 14.133 e modelos de TR:\n{context}\n\nPor favor, ajude o usuário a elaborar um TR de alta qualidade, seguindo a Lei 14.133/2021.\nFaça perguntas específicas sobre o objeto, justificativa, especificações técnicas, critérios de aceitação,\nobrigações da contratada e contratante, e mecanismos de gestão e fiscalização.\n\nResponda em linguagem natural, analisando as informações e raciocinando sobre elas. Seja conciso e direto.\n"""
        )
    def setup_chains(self):
        if llm:
          
            self.collection_chain = self.collection_prompt | llm
        else:
            self.collection_chain = None

# --- Agente ETP --- (Ainda sem generate_document)
class ETPAgent(SpecialistAgent):
    def setup_prompts(self):
        self.collection_prompt = PromptTemplate(
             input_variables=["chat_history", "input", "context"],
             template="""Você é um especialista em Estudos Técnicos Preliminares (ETP) para contratações públicas.\n\nHistórico da conversa:\n{chat_history}\n\nPergunta ou informação do usuário:\n{input}\n\nContexto relevante da Lei 14.133 e modelos de ETP:\n{context}\n\nPor favor, ajude o usuário a elaborar um ETP de alta qualidade, seguindo a Lei 14.133/2021.\nFaça perguntas específicas sobre a necessidade da contratação, análise de alternativas, avaliação de viabilidade,\nidentificação de riscos e estimativa de preços.\n\nResponda em linguagem natural, analisando as informações e raciocinando sobre elas. Seja conciso e direto.\n"""
        )
    def setup_chains(self):
        if llm:
         
            self.collection_chain = self.collection_prompt | llm
        else:
            self.collection_chain = None

# --- Agente Pesquisa de Preço --- (Ainda sem generate_document)
class PesquisaPrecoAgent(SpecialistAgent):
    def setup_prompts(self):
        self.collection_prompt = PromptTemplate(
             input_variables=["chat_history", "input", "context"],
             template="""Você é um especialista em Pesquisa de Preço para contratações públicas.\n\nHistórico da conversa:\n{chat_history}\n\nPergunta ou informação do usuário:\n{input}\n\nContexto relevante da Lei 14.133 e modelos de Pesquisa de Preço:\n{context}\n\nPor favor, ajude o usuário a elaborar uma Pesquisa de Preço de alta qualidade, seguindo a Lei 14.133/2021.\nFaça perguntas específicas sobre o objeto da pesquisa, fontes de referência (ex: Painel de Preços, cotações), \ncritérios de aceitabilidade de preços e memória de cálculo do valor estimado.\n\nResponda em linguagem natural, analisando as informações e raciocinando sobre elas. Seja conciso e direto.\n"""
        )
    def setup_chains(self):
        if llm:
            
            self.collection_chain = self.collection_prompt | llm
        else:
            self.collection_chain = None

# --- Agente Mapa de Risco --- (Ainda sem generate_document)
class MapaRiscoAgent(SpecialistAgent):
    def setup_prompts(self):
        self.collection_prompt = PromptTemplate(
             input_variables=["chat_history", "input", "context"],
             template="""Você é um especialista em Mapa de Riscos para contratações públicas.\n\nHistórico da conversa:\n{chat_history}\n\nPergunta ou informação do usuário:\n{input}\n\nContexto relevante da Lei 14.133 e modelos de Mapa de Riscos:\n{context}\n\nPor favor, ajude o usuário a elaborar um Mapa de Riscos de alta qualidade, seguindo a Lei 14.133/2021.\nFaça perguntas específicas para identificar os principais riscos da contratação (fases de planejamento, seleção e gestão contratual),\nprobabilidade de ocorrência, impacto e possíveis ações de mitigação.\n\nResponda em linguagem natural, analisando as informações e raciocinando sobre elas. Seja conciso e direto.\n"""
        )
    def setup_chains(self):
        if llm:
            
            self.collection_chain = self.collection_prompt | llm
        else:
            self.collection_chain = None

# --- Coordenador de Agentes --- 
class AgentCoordinator:
    def __init__(self, retrievers):
        self.agents = {}
        agent_classes = {
            "dfd": DFDAgent,
            "tr": TRAgent,
            "etp": ETPAgent,
            "pesquisa_preco": PesquisaPrecoAgent,
            "mapa_risco": MapaRiscoAgent
        }
        for agent_type, agent_class in agent_classes.items():
            retriever = retrievers.get(agent_type)
            try:
                self.agents[agent_type] = agent_class(agent_type, retriever)
                if retriever:
                     print(f"Agente {agent_type} inicializado com retriever.")
                else:
                     print(f"Aviso: Agente {agent_type} inicializado SEM retriever. Funcionalidade RAG limitada.")
            except Exception as e:
                 print(f"Erro CRÍTICO ao inicializar agente {agent_type}: {e}")
                 self.agents[agent_type] = None 

        print(f"Agentes registrados no coordenador (podem ter falhado ou estar sem retriever): {list(self.agents.keys())}")

    def determine_agent(self, chat_history):
        """Determina o agente apropriado com base no histórico da conversa."""
        last_user_message = ""
        if chat_history and chat_history[-1]["role"] == "user":
            last_user_message = chat_history[-1]["content"].lower()
        elif chat_history and len(chat_history) > 1 and chat_history[-2]["role"] == "user":
             last_user_message = chat_history[-2]["content"].lower()

        if "dfd" in last_user_message or "formalização de demanda" in last_user_message or "demanda" in last_user_message:
            return "dfd"
        elif "tr" in last_user_message or "termo de referencia" in last_user_message or "referência" in last_user_message:
            return "tr"
        elif "etp" in last_user_message or "estudo tecnico" in last_user_message or "estudo preliminar" in last_user_message:
            return "etp"
        elif "preço" in last_user_message or "pesquisa" in last_user_message or "cotação" in last_user_message:
            return "pesquisa_preco"
        elif "risco" in last_user_message or "mapa" in last_user_message:
            return "mapa_risco"
        else:
            if len(chat_history) > 1:
                for i in range(len(chat_history) - 2, -1, -1):
                     if chat_history[i]["role"] == "assistant":
                          content_lower = chat_history[i]["content"].lower()
                          if "dfd" in content_lower: return "dfd"
                          if "tr" in content_lower or "termo de referência" in content_lower: return "tr"
                          if "etp" in content_lower or "estudo técnico" in content_lower: return "etp"
                          if "pesquisa de preço" in content_lower: return "pesquisa_preco"
                          if "mapa de risco" in content_lower: return "mapa_risco"
            return "indefinido"