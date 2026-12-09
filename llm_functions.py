# Load variables from the .env file into the environment
import os
from dotenv import load_dotenv
from typing import Optional
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import create_agent
from langchain_tavily import TavilySearch
from langchain_core.documents import Document as LangchainDocument
from langchain_core.tools import StructuredTool
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.chains.summarize import load_summarize_chain
import numpy as np
import json

from wordllm_doc import WordLLMDocument, load_document
from fuzzysearch import FuzzySearchIterator
from retriever import Retriever

MAX_CONTEXT_WINDOW = 4096

env=load_dotenv(dotenv_path=".env", override=True)

if not env:
    with open(".env",'w') as config:
        config.write("#Fill keys as needed\\" \
        "#GOOGLE_API_KEY=\\"
        "#TAVILY_API_KEY=\\" \
        "#OPENROUTER_API_KEY=")

gemini_key = os.getenv("GOOGLE_API_KEY")
tavily_key = os.getenv("TAVILY_API_KEY")
openrouter_key = os.getenv("OPENROUTER_API_KEY")

counters = {"search":5,"retrieve":5,"edit":5}
tavily = TavilySearch(api_key=tavily_key)

llm = None

def get_llm():
    global llm
    try:
        if llm is None:
            llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=gemini_key, thinking_level="medium",include_thoughts=True)
        assert llm is not None, "Failed to initialize LLM."
        return llm
    except Exception as e:
        #Fallback system
        llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite", google_api_key=gemini_key, thinking_level="medium",include_thoughts=True)
    return llm

def chunk_text(text:str, chunk_size:int=4000, chunk_overlap:int=200) -> list[LangchainDocument]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=4000, chunk_overlap=200)
    docs = [LangchainDocument(page_content=t) for t in splitter.split_text(text)]
    return docs

def capped_search(**kwargs) -> str:
    counters["search"] -= 1
    if counters["search"] < 0:
        return "Search budget expended. Answer with what you already have."
    try:
        results = tavily.invoke(kwargs)
        return str(results)
    except Exception as e:
        return f"Error during search: {e!r}"
search_tool = StructuredTool.from_function(
    func=capped_search,
    name=tavily.name,
    description=tavily.description,
    args_schema=tavily.args_schema,
)

def content_text(msg) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    # list of content blocks, e.g. [{"type": "text", "text": "..."}]
    return "".join(
        b["text"] for b in c
        if isinstance(b, dict) and b.get("type") == "text"
    )

class WordProcessorAssistant():
    def __init__(self, document_path, model_name:str = "gemini-3.5-flash-lite", verbose:bool = 0, fresh:bool = False) -> None:
        self.llm = get_llm()
        self.doc_path = document_path
        if fresh:
            self.doc = WordLLMDocument(title="New Document", manifest="A general purpose document", blocks=dict())
        else:
            try:
               self.doc = load_document(document_path)
            except Exception as e:
                raise FileNotFoundError(f"Error while trying to load document {document_path}, {e!r}")
        self.retriever = Retriever(self.doc_path,self.doc)
        self.manifest = self.doc.manifest
        self.verbose = verbose
        self.fsiterator:FuzzySearchIterator | None = None
        self.selection: tuple[tuple[int,int],tuple[int,int]] = ((0,0),(0,0))
        self.save_doc_and_retriever(self.doc.get_text())

    def save_doc_and_retriever(self,text):
        self.doc.update_from_text(text)
        synced_blocks = self.retriever.sync(self.doc)
        self.retriever._save()
        self.doc.save(self.doc_path)
        return synced_blocks

    def summarize_doc(self, document: WordLLMDocument, context_window_size: int) -> str:
        try:
            text = document.get_text()
            if len(text) > context_window_size:
                #If text is long, use map-reduce technique to summarize in chunks
                docs = chunk_text(text, chunk_size=context_window_size, chunk_overlap=200)
                return load_summarize_chain(self.llm, chain_type="map_reduce").invoke({"input_documents": docs})["output_text"]
            #Otherwise, just use the whole text
            return text
        except Exception as e:
            return f"Error during summarization: {e!r}"

    def reset_counters(self):
        global counters 
        counters = {"search":5,"retrieve":5,"edit":5}
        if self.verbose:
            print(counters)

    def retrieve(self, query:str):
        try:
            counters['retrieve']-=1
            if counters['retrieve'] >= 0:
                scores = self.retriever.search(query)        
                top = np.argsort(-scores)
                response = ""
                response_len = 0
                chunk_num=0
                for index in top:
                    lo = max(0,index-2)
                    hi = min(index+2,len(self.doc.blocks)-1)
                    needed_indices = range(lo,hi)
                    neighbor_blocks = [self.doc.blocks[i] for i in needed_indices]
                    text = "\n".join([f"(Block ID:{b.id}, Block Text:\"{b.text}\n\")," for b in neighbor_blocks])
                    text = f"Chunk {chunk_num} similarity {float(scores[index])}: ["+text+f"],"
                    text_len = len(text)
                    if text_len + response_len < MAX_CONTEXT_WINDOW:
                        response += text
                        response_len += text_len
                    else:
                        break
                    chunk_num += 1
            
                if self.verbose: response = "query:{query}, response:"+response
                return response
            else:
                return "Retrieval budget reached. Respond with what you already have."
        except Exception as e:
            return f"Error retrieving context: {e!r}"



    def modify_manifest(self, new_manifest:str) -> str:
        self.doc.manifest = new_manifest
        self.doc.save(self.doc_path)
        return f"Manifest updated"

    def rename_document(self, new_title:str) -> str:
        self.doc.title = new_title
        self.doc.save(self.doc_path)
        return f"Document title updated"

    def create_fsiterator(self, block_ids:list[str])-> str:
        try:
            nonmatch = set(block_ids)-set([b.id for b in self.doc.blocks])
            if len(nonmatch)==0:
                self.fsiterator = FuzzySearchIterator(block_ids)
                res = "Iterator created successfully."
                return res
            else:
                return f"{nonmatch} was not in the document block list. Double check it."
        except Exception as e:
            return f"Error creating fsiterator {e!r}"

    def destroy_fsiterator(self):
        self.fsiterator = None
        return

    def fsiterator_next(self) -> Optional[int]:
        """Outputs the line number of the next block_id in the iterator"""
        if self.fsiterator:
            id = self.fsiterator.next()
            try:
                return self.doc.index[id]
            except:
                self.doc.reindex()
                return self.doc.index[id]
        else: 
            return None

    def fsiterator_prev(self) -> Optional[int]:
        """Outputs the line number of the previous block_id in the iterator"""
        if self.fsiterator:
            id = self.fsiterator.prev()
            try:
                return self.doc.index[id]
            except:
                self.doc.reindex()
                return self.doc.index[id]
    
    def answer_question(self, question:str, selected:Optional[str] = None, selected_location:tuple[tuple[int,int],tuple[int,int]]=((0,0),(0,0))) -> str:
        self.reset_counters()
        ((r1,c1),(r2,c2)) = selected_location
        blocks = self.doc.blocks
        assert (0<=r1<=r2<len(blocks)), "Assert the selection is valid for the document."
        selected_blocks =  [self.doc.blocks[ri] for ri in range(r1,r2+1)]
        startbuffer=blocks[r1].text[:c1]
        endbuffer=blocks[r2].text[c2:]
        prompt = f"Document title: {self.doc.title} Document manifest: {self.manifest}\n Question: {question}"
        agent_state = {"messages":[{"role":"user","content":prompt}]}
        if selected:
            focus_prompt = f"I have selected text selected within the document for you to focus on and interact with. The selection arrives as a JSON object. Its fields are data:\\ \
            - block_ids: id list of the blocks containing selection \\ \
            - left_buffer: the text immidiately preceding the selection. This cannot be edited. \\ \
            - selected_text: the text the user selected. You have permission to replace this with the edit_block tool if and only if requested by the user. \\ \
            - right_buffer: the text immidiately following the selection. This cannot be edited. \\ \
            {json.dumps({"selected_block_ids": [b.id for b in selected_blocks],
                            "left_buffer": startbuffer,
                            "selected_text": selected,
                            "right_buffer": endbuffer,
                            "left_buffer_location": (r1,c1),
                            "right_buffer_location": (r2,c2)
                             })}"
            agent_state["messages"].insert(0,{"role":"user","content":focus_prompt})

        modify_manifest_tool = StructuredTool.from_function(self.modify_manifest, name="modify_manifest", description="Used to change the document manifest to match the new_manifest string. The new_manifest describes a change in the intended tone, style, and 'vibes' of the document, not the factual details or events. Use this tool if and only if the user explictly requests such a change. It does not change the document text, and should not be used as such.")
        rename_document_tool = StructuredTool.from_function(self.rename_document,name="rename_document",description="Used to change the internal title of the document to match the new_title string. Note that this does not change the file name in memory.")
        retriever_tool = StructuredTool.from_function(self.retrieve,name="retrieve",description="When a user's request requires information from the document, call this tool for fuzzy semantic search for information pertaining to 'query', returning chunks of text surrounding the semantically similar block up to a length set in the configuration. For unknown names and words, consider followup questions to retrieve or tavily_search")
        create_fsiterator_tool = StructuredTool.from_function(self.create_fsiterator, name="create_fsiterator", description="If a user makes a request like (highlight, quote, reference) sections of text, call this tool with the relevant block_ids to create an iterator object that will be visible on the user interface as a highlighted text selection.  If you want to bring a passage to a user's attention, create_fsiterator with the relevant block_ids to highlight these blocks on the user interface. Do not put strings other than valid block ids into the list.")
        
        WINDOW = 32
        tempstartbuffer=""
        tempendbuffer=""

        def edit_block(block_id:str,text_parameter:str) -> str:
            try:
                counters["edit"] -= 1
                if counters["edit"] >= 0:
                    ri = self.doc.index[block_id]
                    block = blocks[self.doc.index[block_id]]
                    if ri < r1 or r2 < ri:
                        return "This block is outside the user's selected range, and therefore should not be modified. Ask the user to confirm intent."
                    #If the block contains the endpoint of the selected range (ri==r1)|(ri==r2), enforce the constraint based on one or both columns. Otherwise, tool is free to modify everything.
                    if r1==ri:
                        tempstartbuffer = startbuffer
                    if ri==r2:
                        tempendbuffer = endbuffer
                    block.update_from_text(tempstartbuffer+text_parameter+tempendbuffer)
                    prev_words = tempstartbuffer.split()
                    if len(prev_words) > 0:
                        tempstartbuffer=" ".join(prev_words[-2:])
                    next_words = tempendbuffer.split()
                    if len(next_words)>0:
                        tempendbuffer=" ".join(next_words[:1])
                    
                    return f"The neighboring text is now: \"{tempstartbuffer}{text_parameter}{tempendbuffer}\" Verify that this has the correct spacing and punctuation before and after each word. If words are touching or improperly spaced, diagnose the problem and reason through how to change text_parameter to make the spacing correct before trying again."
                else:
                    return "Edit budget expended. Inform the user of what you have done so far, and ask for further prompting."
            except Exception as e:
                return f"Exception during edit: {e!r}"
        edit_block_tool = StructuredTool.from_function(edit_block,name="edit_block",description="If the user requests actions like (write, edit, check, insert, replace), edit_block replaces the user's selected_text with text_parameter, limited to the portion contained in one block. If the user's selection contains multiple blocks, this tool can only edit the blocks one at a time. This tool can only edit the user's selected_text, and it will always preserve the buffers outside the user's selection. Create text_parameter so that it can be substituted for the user's selection, preserving the spaces, punctuation, and asterisks at the beginning and end of the original selected text. Do not write any text replacing anything in left_buffer or right_buffer, as these are outside the user's selection and will remain unchanged.")

        agent = create_agent(self.llm, tools=[search_tool,modify_manifest_tool,rename_document_tool,retriever_tool,create_fsiterator_tool,edit_block_tool], system_prompt="You are a secretary that can read, interact with, and answer questions about a specific document. Step through each instruction in the request when planning your response. Call 'retrieve' and 'tavily_search' at least once, and optionally make followup queries to get clarifying details about information revealed by the initial search before answering. It is preferable to interact using the edit or create tools rather than copying blocks of text to and from the response text content.")

        result = agent.invoke(input=agent_state,)
        if self.verbose > 0:
            parts = [str(counters)]
            for msg in result["messages"]:
                if msg.type == "ai" and msg.tool_calls:
                    for call in msg.tool_calls:
                        parts.append(f"**Tool call:** {call['name']}\n```json\n{call['args']}\n```")
                        text = repr(msg)[: self.verbose]
                else:
                    text = repr(msg)[: self.verbose]
                parts.append(f"**{msg.type}:**\n{text}")
            parts.append(content_text(result["messages"][-1]))
            return "\n---\n".join(parts)

        return content_text(result["messages"][-1])