"""
Web UI for RAG-Enabled Codebase Documentation Assistant using Gradio.

Provides a user-friendly interface for:
- Querying the codebase
- Viewing database status
- Ingesting new codebases
- Viewing source references
"""

import gradio as gr
from pathlib import Path
from typing import List, Tuple
import logging

from .vector_database import VectorDatabase
from .multi_agent_system import MultiAgentSystem
from .ingestion import IngestionPipeline

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RAGAssistantUI:
    """Web UI for RAG Assistant."""
    
    def __init__(self, db_path: str = "./chroma_db", model_name: str = "codellama"):
        """Initialize the UI with database and model."""
        self.db_path = db_path
        self.model_name = model_name
        self.vector_db = None
        self.system = None
        self.pipeline = None
        
    def initialize_components(self):
        """Lazy initialization of components."""
        try:
            if self.vector_db is None:
                logger.info("Initializing vector database...")
                self.vector_db = VectorDatabase(persist_directory=self.db_path)
                logger.info("Initializing multi-agent system...")
                self.system = MultiAgentSystem(self.vector_db, self.model_name)
                logger.info("Initializing ingestion pipeline...")
                self.pipeline = IngestionPipeline(self.vector_db)
                logger.info("All components initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize components: {e}")
            raise
    
    def get_status(self) -> str:
        """Get database status information."""
        try:
            self.initialize_components()
            info = self.vector_db.get_collection_info()
            
            # Get LLM provider info
            import os
            provider = os.getenv("LLM_PROVIDER", "ollama")
            provider_emoji = {"ollama": "🏠", "groq": "⚡", "gemini": "🌟"}.get(provider, "🤖")
            
            status_text = f"""
### 📊 Database Status

- **Database Path**: `{self.db_path}`
- **Collection**: {info.get('collection_name', 'code_chunks')}
- **Total Chunks**: **{info.get('total_chunks', 0):,}**
- **Encryption**: {'✅ Enabled' if info.get('encryption_enabled', False) else '❌ Disabled'}
- **LLM Provider**: {provider_emoji} {provider.upper()}
- **Model**: {self.model_name}

---
✅ System is ready to answer questions!
"""
            return status_text
        except Exception as e:
            return f"❌ Error getting status: {str(e)}"
    
    def process_query(self, query: str, history: List) -> Tuple[List, str]:
        """Process a user query and return response with sources."""
        if not query.strip():
            return history if history else [], ""
        
        # Initialize history if None
        if history is None:
            history = []
        
        try:
            self.initialize_components()
            
            # Check if system is initialized
            if self.system is None:
                error_msg = "❌ Error: System not initialized. Please check the logs."
                history.append({"role": "user", "content": query})
                history.append({"role": "assistant", "content": error_msg})
                return history, ""
            
            # Process the query
            result = self.system.process_query(query)
            
            # Format response
            response = result.get('response', 'No response generated')
            
            # Format sources
            sources_text = ""
            if result.get('sources'):
                sources_text = "\n\n---\n### 📚 Sources:\n"
                for i, source in enumerate(result['sources'][:5], 1):
                    file_path = source.get('file_path', 'Unknown')
                    name = source.get('name', 'Unknown')
                    node_type = source.get('node_type', 'Unknown')
                    line_range = source.get('line_range', 'N/A')
                    sources_text += f"\n**{i}.** `{file_path}:{name}`\n"
                    sources_text += f"   - Type: {node_type}\n"
                    sources_text += f"   - Lines: {line_range}\n"
            
            full_response = response + sources_text
            
            # Add to history in dictionary format for Gradio 6.x
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": full_response})
            
            return history, ""
            
        except Exception as e:
            error_msg = f"❌ Error: {str(e)}"
            history.append({"role": "user", "content": query})
            history.append({"role": "assistant", "content": error_msg})
            return history, ""
    
    def ingest_codebase(self, root_path: str, patterns: str, progress=gr.Progress()) -> str:
        """Ingest a codebase into the database."""
        try:
            if not root_path.strip():
                return "❌ Please provide a root path"
            
            self.initialize_components()
            
            # Parse patterns
            pattern_list = [p.strip() for p in patterns.split(',') if p.strip()]
            if not pattern_list:
                pattern_list = ["*.py"]
            
            progress(0, desc="Starting ingestion...")
            
            # Run ingestion
            root = Path(root_path)
            stats = self.pipeline.ingest_codebase(root, pattern_list)
            
            progress(1, desc="Ingestion complete!")
            
            # Format results
            result_text = f"""
### ✅ Ingestion Complete!

- **Files Found**: {stats.get('total_files', 0)}
- **Files Processed**: {stats.get('processed_files', 0)}
- **Chunks Created**: {stats.get('total_chunks', 0)}
- **Embeddings Generated**: {stats.get('total_embeddings', 0)}
- **Failed Files**: {stats.get('failed_files', 0)}
- **Status**: {stats.get('status', 'unknown').upper()}

---
Duration: {stats.get('duration', 0):.2f} seconds
"""
            
            if stats.get('failed_file_list'):
                result_text += f"\n\n**Failed Files** ({len(stats['failed_file_list'])}):\n"
                for file in stats['failed_file_list'][:5]:
                    result_text += f"- {file}\n"
                if len(stats['failed_file_list']) > 5:
                    result_text += f"- ... and {len(stats['failed_file_list']) - 5} more\n"
            
            return result_text
            
        except Exception as e:
            return f"❌ Error during ingestion: {str(e)}"
    
    def create_interface(self) -> gr.Blocks:
        """Create the Gradio interface."""
        
        with gr.Blocks(title="RAG Assistant") as interface:
            gr.Markdown("""
# 🤖 RAG-Enabled Codebase Documentation Assistant

Ask questions about your codebase and get AI-powered answers with source references!

**100% FREE** - All processing happens locally on your machine.
""")
            
            with gr.Tabs():
                # Tab 1: Query Interface
                with gr.Tab("💬 Ask Questions"):
                    gr.Markdown("### Chat with your codebase")
                    
                    chatbot = gr.Chatbot(
                        label="Conversation",
                        height=500,
                        show_label=True
                    )
                    
                    with gr.Row():
                        query_input = gr.Textbox(
                            label="Your Question",
                            placeholder="e.g., How does the ingestion pipeline work?",
                            lines=2,
                            scale=4
                        )
                        submit_btn = gr.Button("Ask", variant="primary", scale=1)
                    
                    gr.Examples(
                        examples=[
                            "What classes are available in the codebase?",
                            "How does the vector database work?",
                            "Explain the multi-agent system",
                            "How are embeddings generated?",
                            "What security features are implemented?"
                        ],
                        inputs=query_input,
                        label="Example Questions"
                    )
                    
                    clear_btn = gr.Button("Clear Chat")
                    
                    # Event handlers
                    submit_btn.click(
                        fn=self.process_query,
                        inputs=[query_input, chatbot],
                        outputs=[chatbot, query_input]
                    )
                    
                    query_input.submit(
                        fn=self.process_query,
                        inputs=[query_input, chatbot],
                        outputs=[chatbot, query_input]
                    )
                    
                    clear_btn.click(lambda: ([], ""), outputs=[chatbot, query_input])
                
                # Tab 2: Database Status
                with gr.Tab("📊 Database Status"):
                    gr.Markdown("### Current Database Information")
                    
                    status_output = gr.Markdown()
                    refresh_btn = gr.Button("🔄 Refresh Status", variant="secondary")
                    
                    refresh_btn.click(
                        fn=self.get_status,
                        outputs=status_output
                    )
                    
                    # Load status on startup
                    interface.load(fn=self.get_status, outputs=status_output)
                
                # Tab 3: Ingest Codebase
                with gr.Tab("📥 Ingest Codebase"):
                    gr.Markdown("""
### Add New Code to Database

Ingest a codebase to make it searchable. This will parse the code, create chunks, 
generate embeddings, and store them in the database.
""")
                    
                    with gr.Row():
                        root_path_input = gr.Textbox(
                            label="Root Path",
                            placeholder="e.g., C:\\path\\to\\your\\project",
                            lines=1,
                            scale=3
                        )
                        patterns_input = gr.Textbox(
                            label="File Patterns",
                            value="*.py",
                            placeholder="e.g., *.py, *.js",
                            lines=1,
                            scale=1
                        )
                    
                    ingest_btn = gr.Button("🚀 Start Ingestion", variant="primary")
                    ingest_output = gr.Markdown()
                    
                    gr.Markdown("""
**Tips:**
- Use absolute paths for best results
- Separate multiple patterns with commas: `*.py, *.js, *.ts`
- Ingestion may take a few minutes for large codebases
- Currently only Python files are fully supported
""")
                    
                    ingest_btn.click(
                        fn=self.ingest_codebase,
                        inputs=[root_path_input, patterns_input],
                        outputs=ingest_output
                    )
                
                # Tab 4: Help
                with gr.Tab("❓ Help"):
                    gr.Markdown("""
## How to Use

### 1. Ask Questions
Go to the "Ask Questions" tab and type your question about the codebase. The AI will:
- Retrieve relevant code chunks
- Analyze them using the multi-agent system
- Generate a comprehensive answer
- Show source references

### 2. Check Status
View database statistics including:
- Number of indexed chunks
- Database location
- Current model being used

### 3. Ingest Code
Add new codebases to the database:
- Provide the root path of your project
- Specify file patterns (e.g., `*.py`)
- Click "Start Ingestion"

## Example Questions

- "What classes are available?"
- "How does [component] work?"
- "Explain the [feature] implementation"
- "What methods does [class] have?"
- "How is [functionality] implemented?"

## Features

✅ **100% Local Processing** - No internet required, no API costs
✅ **Multi-Agent System** - Specialized agents for different query types
✅ **Source References** - See exactly which code was used
✅ **Free & Open Source** - Uses Ollama for local LLM

## Requirements

- Ollama installed with codellama model
- Python 3.8+
- All dependencies from requirements.txt

## Troubleshooting

**Slow responses?** First query loads models, subsequent queries are faster.

**No results?** Make sure you've ingested a codebase first.

**Errors?** Check that Ollama is running: `ollama list`
""")
            
            gr.Markdown("""
---
<div style="text-align: center; color: #666;">
    <p>RAG-Enabled Codebase Documentation Assistant | 100% FREE Local Processing</p>
</div>
""")
        
        return interface
    
    def launch(self, **kwargs):
        """Launch the web interface."""
        interface = self.create_interface()
        interface.launch(**kwargs)


def main():
    """Main entry point for the web UI."""
    import argparse
    
    parser = argparse.ArgumentParser(description="RAG Assistant Web UI")
    parser.add_argument("--db-path", type=str, default="./chroma_db", help="Database path")
    parser.add_argument("--model", type=str, default="codellama", help="Ollama model name")
    parser.add_argument("--port", type=int, default=7860, help="Port to run on")
    parser.add_argument("--share", action="store_true", help="Create public share link")
    
    args = parser.parse_args()
    
    ui = RAGAssistantUI(db_path=args.db_path, model_name=args.model)
    ui.launch(server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
