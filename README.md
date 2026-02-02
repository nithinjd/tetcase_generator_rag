# 🧪 Test Case Generator

A **RAG (Retrieval-Augmented Generation)** powered test case generation tool designed to work with **GitHub Copilot in VS Code**. Upload your test documentation PDFs, and the system will use that knowledge to help you generate comprehensive test cases.

## 🎯 Overview

This tool solves the problem of generating consistent, high-quality test cases by:

1. **Indexing** your existing test documentation (PDFs)
2. **Retrieving** relevant context when you request test cases
3. **Generating** prompts enriched with your organizational patterns
4. **Using** GitHub Copilot to generate the actual test cases

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│   Your PDF      │────▶│  RAG Pipeline    │────▶│ Context-Rich    │
│   Test Docs     │     │  (Local LLM      │     │ Prompt for      │
│                 │     │   Embeddings)    │     │ GitHub Copilot  │
└─────────────────┘     └──────────────────┘     └─────────────────┘
                               ▲
                               │
                        ┌──────┴──────┐
                        │ "Generate   │
                        │  login test │
                        │  cases"     │
                        └─────────────┘
```

## ✨ Features

- 📄 **PDF Processing**: Extract text from test documentation PDFs
- 🧠 **Local Embeddings**: Uses sentence-transformers (no API keys needed)
- 💾 **Persistent Storage**: ChromaDB for vector storage
- 🎨 **Multiple Interfaces**: CLI and Web UI (Streamlit)
- 📋 **Prompt Templates**: Optimized for GitHub Copilot Chat
- 🔍 **Semantic Search**: Find relevant test patterns in your docs

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or copy the project
cd test-case-generator

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Add Your Test Documentation

Place your PDF files in the `data/pdfs` directory:

```
test-case-generator/
└── data/
    └── pdfs/
        ├── test-specifications.pdf
        ├── api-test-cases.pdf
        └── ui-test-documentation.pdf
```

### 3. Index Your Documents

```bash
cd src
python main.py ingest
```

### 4. Generate Test Cases

```bash
# Generate a prompt for test cases
python main.py generate "Generate test cases for user authentication with email and password"

# The prompt is automatically copied to your clipboard!
```

### 5. Use with GitHub Copilot

1. Open VS Code with GitHub Copilot extension installed
2. Open Copilot Chat (`Ctrl+Shift+I` or click the Copilot icon)
3. Paste the generated prompt
4. Copilot will generate test cases using your context!

## 📖 Usage

### Command Line Interface

```bash
# Show help
python main.py --help

# Index all PDFs
python main.py ingest

# Force reindex (clear and rebuild)
python main.py ingest --force

# Add a single PDF
python main.py add /path/to/new-tests.pdf

# Generate test case prompt
python main.py generate "test cases for shopping cart checkout"

# Search the knowledge base
python main.py search "authentication"

# Interactive mode
python main.py interactive

# Show statistics
python main.py stats
```

### Web Interface

```bash
# Start the Streamlit web UI
cd src
streamlit run app.py
```

Then open http://localhost:8501 in your browser.

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `--pdf-dir` | Directory containing PDFs | `data/pdfs` |
| `--db-dir` | Vector database directory | `db` |
| `--model` | Embedding model size (small/medium/large) | `small` |
| `--results` | Number of context results | `5` |
| `--style` | Prompt style (copilot/full/minimal) | `copilot` |

## 🎨 Prompt Styles

### Copilot Style (Default)
Optimized for VS Code Copilot Chat with `@workspace` support:
```
@workspace I need to generate test cases based on our testing documentation.

**Context from our test documentation:**
[Retrieved context here]

**My request:**
Generate test cases for user login...
```

### Full Style
Complete prompt with system instructions (works with any LLM):
```
You are a test case generation assistant...

## Context from Test Documentation
[Retrieved context]

## Your Task
[User query]
```

### Minimal Style
Just the essentials:
```
Reference Test Cases:
[Context]

Generate test cases for: [Query]
```

## 📁 Project Structure

```
test-case-generator/
├── src/
│   ├── __init__.py
│   ├── main.py              # CLI application
│   ├── app.py               # Streamlit web UI
│   ├── pdf_processor.py     # PDF text extraction
│   ├── text_chunker.py      # Document chunking
│   ├── vector_store.py      # Embeddings & ChromaDB
│   ├── rag_pipeline.py      # RAG orchestration
│   └── prompt_templates.py  # Test case templates
├── data/
│   └── pdfs/                # Your PDF documents
├── db/                      # Vector database (auto-created)
├── templates/               # Additional templates
├── .vscode/
│   ├── settings.json
│   └── launch.json
├── requirements.txt
└── README.md
```

## 🔧 Configuration

### Embedding Models

| Model | Size | Speed | Quality |
|-------|------|-------|---------|
| `small` | 80MB | Fast | Good |
| `medium` | 420MB | Medium | Better |
| `large` | 420MB | Medium | Best for QA |

```bash
# Use a larger model for better results
python main.py generate "test query" --model large
```

### Chunk Settings

Modify in `rag_pipeline.py`:
```python
RAGPipeline(
    chunk_size=1000,      # Characters per chunk
    chunk_overlap=200     # Overlap between chunks
)
```

## 💡 Tips for Best Results

### 1. Quality PDFs
- Use well-structured test documentation
- Include clear test case formats with IDs, steps, expected results
- Organize by feature or module

### 2. Specific Queries
❌ "Generate test cases"
✅ "Generate test cases for user registration with email verification, including edge cases for invalid emails and duplicate accounts"

### 3. Iterative Refinement
- If results aren't ideal, try different queries
- Add more context in your request
- Use different prompt styles

### 4. Copilot Features
- Use `@workspace` to include your project context
- Try Copilot's inline suggestions after generating
- Combine with Copilot's code generation

## 🛠️ Troubleshooting

### "No relevant context found"
- Make sure PDFs are in `data/pdfs/`
- Run `python main.py ingest` to index documents
- Check that PDFs contain extractable text (not scanned images)

### Slow embedding generation
- Use `--model small` for faster processing
- Reduce `--results` count
- Consider batching large PDF imports

### Memory issues
- Use smaller embedding model
- Process PDFs in batches
- Increase system swap space

## 🔮 Future Enhancements

- [ ] VS Code extension for direct integration
- [ ] Support for more document types (DOCX, HTML)
- [ ] Fine-tuned embeddings for test documentation
- [ ] Test case validation and coverage analysis
- [ ] Export to test management tools (Jira, TestRail)

## 📝 License

MIT License - Feel free to use and modify!

## 🤝 Contributing

Contributions welcome! Please feel free to submit issues and pull requests.

---

Made with ❤️ for better test case generation
