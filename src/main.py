#!/usr/bin/env python3
"""
Test Case Generator - Main CLI Application
A RAG-based test case generation tool for use with GitHub Copilot
"""

import argparse
import sys
from pathlib import Path
from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.table import Table
from rich.prompt import Prompt, Confirm
import pyperclip

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from rag_pipeline import RAGPipeline, PromptBuilder


console = Console()


class TestCaseGeneratorCLI:
    """Command-line interface for the test case generator"""
    
    def __init__(self):
        self.pipeline = None
        self.initialized = False
    
    def initialize(
        self,
        pdf_dir: str = "data/pdfs",
        db_dir: str = "db",
        model_size: str = "small"
    ):
        """Initialize the RAG pipeline"""
        console.print("[bold blue]Initializing Test Case Generator...[/]")
        
        try:
            self.pipeline = RAGPipeline(
                pdf_directory=pdf_dir,
                db_directory=db_dir,
                embedding_model_size=model_size
            )
            self.initialized = True
            console.print("[bold green]✓ Initialization complete![/]")
        except Exception as e:
            console.print(f"[bold red]✗ Initialization failed: {e}[/]")
            raise
    
    def ingest(self, force: bool = False):
        """Ingest PDFs into the vector store"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        console.print("\n[bold blue]Ingesting PDF documents...[/]")
        stats = self.pipeline.ingest_pdfs(force_reindex=force)
        
        table = Table(title="Ingestion Results")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Total PDFs Found", str(stats["total_pdfs"]))
        table.add_row("New PDFs Processed", str(stats["new_pdfs"]))
        table.add_row("Skipped (Already Indexed)", str(stats["skipped_pdfs"]))
        table.add_row("Total Chunks Created", str(stats["total_chunks"]))
        table.add_row("New Chunks Added", str(stats["new_chunks"]))
        
        console.print(table)
    
    def add_pdf(self, filepath: str):
        """Add a single PDF to the system"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        console.print(f"\n[bold blue]Adding PDF: {filepath}[/]")
        result = self.pipeline.ingest_single_pdf(filepath)
        
        if result["success"]:
            console.print(f"[bold green]✓ Successfully added {result['filename']}[/]")
            console.print(f"  Pages: {result['pages']}")
            console.print(f"  Chunks: {result['chunks_added']}")
        else:
            console.print(f"[bold red]✗ Failed: {result.get('error', 'Unknown error')}[/]")
    
    def stats(self):
        """Show pipeline statistics"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        stats = self.pipeline.get_stats()
        vs_stats = stats["vector_store"]
        
        console.print("\n[bold blue]Pipeline Statistics[/]")
        
        table = Table(title="Vector Store")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        
        table.add_row("Total Chunks", str(vs_stats["total_chunks"]))
        table.add_row("Unique Sources", str(vs_stats["unique_sources"]))
        table.add_row("Total Characters", f"{vs_stats['total_characters']:,}")
        table.add_row("Embedding Model", vs_stats["embedding_model"])
        table.add_row("Embedding Dimension", str(vs_stats["embedding_dimension"]))
        
        console.print(table)
        
        if vs_stats["sources"]:
            console.print("\n[bold]Indexed Sources:[/]")
            for source, count in vs_stats["sources"].items():
                console.print(f"  • {Path(source).name}: {count} chunks")
    
    def generate(
        self,
        query: str,
        n_results: int = 5,
        prompt_style: str = "copilot",
        copy_to_clipboard: bool = True
    ):
        """Generate a prompt for test case creation"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        console.print(f"\n[bold blue]Generating prompt for:[/] {query}")
        
        # Retrieve relevant context
        retrieval_result = self.pipeline.retrieve(query, n_results=n_results)
        
        if not retrieval_result.contexts:
            console.print("[bold yellow]⚠ No relevant context found in the knowledge base.[/]")
            console.print("Make sure you have ingested PDFs using the 'ingest' command.")
            return
        
        console.print(f"[dim]Found {retrieval_result.total_results} relevant contexts[/]")
        
        # Build prompt based on style
        if prompt_style == "copilot":
            prompt = PromptBuilder.build_copilot_prompt(query, retrieval_result)
        elif prompt_style == "minimal":
            prompt = PromptBuilder.build_minimal_prompt(query, retrieval_result)
        else:
            prompt = PromptBuilder.build_prompt(query, retrieval_result)
        
        # Display prompt
        console.print("\n" + "="*60)
        console.print("[bold green]Generated Prompt:[/]")
        console.print("="*60 + "\n")
        console.print(Panel(prompt, border_style="green"))
        
        # Copy to clipboard
        if copy_to_clipboard:
            try:
                pyperclip.copy(prompt)
                console.print("\n[bold green]✓ Prompt copied to clipboard![/]")
                console.print("[dim]Paste it in VS Code Copilot Chat to generate test cases.[/]")
            except Exception:
                console.print("\n[yellow]Could not copy to clipboard. Please copy manually.[/]")
        
        return prompt
    
    def interactive(self):
        """Run interactive mode"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        console.print("\n[bold blue]═══ Interactive Mode ═══[/]")
        console.print("Enter your test case requirements. Type 'quit' to exit.\n")
        
        while True:
            try:
                query = Prompt.ask("\n[bold cyan]Your requirement[/]")
                
                if query.lower() in ['quit', 'exit', 'q']:
                    console.print("[dim]Goodbye![/]")
                    break
                
                if not query.strip():
                    continue
                
                self.generate(query)
                
            except KeyboardInterrupt:
                console.print("\n[dim]Interrupted. Goodbye![/]")
                break
    
    def search(self, query: str, n_results: int = 5):
        """Search the knowledge base"""
        if not self.initialized:
            console.print("[bold red]Pipeline not initialized. Run init first.[/]")
            return
        
        console.print(f"\n[bold blue]Searching for:[/] {query}")
        
        result = self.pipeline.retrieve(query, n_results=n_results)
        
        if not result.contexts:
            console.print("[yellow]No results found.[/]")
            return
        
        console.print(f"\n[bold]Found {result.total_results} results:[/]\n")
        
        for i, ctx in enumerate(result.contexts, 1):
            source = Path(ctx['metadata'].get('source', 'unknown')).name
            similarity = ctx.get('similarity', 0)
            
            console.print(f"[bold cyan]Result {i}[/] (similarity: {similarity:.2%})")
            console.print(f"[dim]Source: {source}[/]")
            console.print(Panel(ctx['content'][:500] + "..." if len(ctx['content']) > 500 else ctx['content']))
            console.print()


def main():
    parser = argparse.ArgumentParser(
        description="Test Case Generator - RAG-based test case generation for GitHub Copilot",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s ingest                      # Index all PDFs in data/pdfs
  %(prog)s generate "login test cases" # Generate prompt for test cases
  %(prog)s search "authentication"     # Search the knowledge base
  %(prog)s interactive                 # Start interactive mode
  %(prog)s stats                       # Show statistics
        """
    )
    
    parser.add_argument(
        "command",
        choices=["ingest", "generate", "search", "stats", "interactive", "add"],
        help="Command to execute"
    )
    
    parser.add_argument(
        "query",
        nargs="?",
        help="Query for generate/search commands, or filepath for add command"
    )
    
    parser.add_argument(
        "--pdf-dir",
        default="data/pdfs",
        help="Directory containing PDF files (default: data/pdfs)"
    )
    
    parser.add_argument(
        "--db-dir",
        default="db",
        help="Directory for vector database (default: db)"
    )
    
    parser.add_argument(
        "--model",
        choices=["small", "medium", "large"],
        default="small",
        help="Embedding model size (default: small)"
    )
    
    parser.add_argument(
        "--results", "-n",
        type=int,
        default=5,
        help="Number of results to retrieve (default: 5)"
    )
    
    parser.add_argument(
        "--style",
        choices=["copilot", "full", "minimal"],
        default="copilot",
        help="Prompt style (default: copilot)"
    )
    
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force reindex all documents"
    )
    
    parser.add_argument(
        "--no-copy",
        action="store_true",
        help="Don't copy prompt to clipboard"
    )
    
    args = parser.parse_args()
    
    # Initialize CLI
    cli = TestCaseGeneratorCLI()
    
    try:
        cli.initialize(
            pdf_dir=args.pdf_dir,
            db_dir=args.db_dir,
            model_size=args.model
        )
    except Exception as e:
        console.print(f"[bold red]Failed to initialize: {e}[/]")
        sys.exit(1)
    
    # Execute command
    if args.command == "ingest":
        cli.ingest(force=args.force)
    
    elif args.command == "add":
        if not args.query:
            console.print("[bold red]Please provide a PDF filepath[/]")
            sys.exit(1)
        cli.add_pdf(args.query)
    
    elif args.command == "generate":
        if not args.query:
            console.print("[bold red]Please provide a query for test case generation[/]")
            sys.exit(1)
        cli.generate(
            args.query,
            n_results=args.results,
            prompt_style=args.style,
            copy_to_clipboard=not args.no_copy
        )
    
    elif args.command == "search":
        if not args.query:
            console.print("[bold red]Please provide a search query[/]")
            sys.exit(1)
        cli.search(args.query, n_results=args.results)
    
    elif args.command == "stats":
        cli.stats()
    
    elif args.command == "interactive":
        cli.interactive()


if __name__ == "__main__":
    main()
