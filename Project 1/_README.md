text
# 📚 Universal PDF Q&A System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.1+-green.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-red.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)
![Status](https://img.shields.io/badge/Status-Production-success.svg)

**An intelligent PDF question-answering system with 3-way query routing for optimal response accuracy**

[Live Demo](#) • [Documentation](#features) • [Report Bug](#contributing) • [Request Feature](#contributing)

</div>

---

## 🎯 Overview

Traditional RAG (Retrieval-Augmented Generation) systems treat all queries identically, leading to suboptimal responses for specific query types. This system solves that problem with **intelligent query routing** that automatically detects the intent and routes questions to the most appropriate processing method.

### ✨ Key Features

- **🧠 Intelligent Query Detection** - Automatically identifies query type using pattern matching
- **🎯 3-Way Routing System**
  - **Page-Specific Queries** → Direct full-page content retrieval
  - **Structure Queries** → Pre-extracted document metadata access
  - **Semantic Queries** → Vector similarity search with MMR
- **💾 Full Document Storage** - Complete pages stored separately for instant access
- **📑 Automatic Structure Extraction** - Detects chapters, sections, and table of contents
- **⚡ Production-Ready Caching** - Persistent vector store and metadata storage
- **🎨 Modern UI** - Clean Streamlit interface with real-time processing status

---

## 🏗️ Architecture

┌─────────────────────────────────────────────────────────────┐
│ User Query │
└──────────────────────┬──────────────────────────────────────┘
│
▼
┌─────────────────────────────┐
│ Query Type Detector │
│ (Regex Pattern Matching) │
└─────────────┬───────────────┘
│
┌──────────────┼──────────────┐
│ │ │
▼ ▼ ▼
┌──────────────┐ ┌──────────┐ ┌──────────────┐
│ Page Query │ │Structure │ │ Semantic │
│ Handler │ │ Query │ │ Search │
│ │ │ Handler │ │ (Vector) │
└──────┬───────┘ └────┬─────┘ └──────┬───────┘
│ │ │
▼ ▼ ▼
┌──────────────┐ ┌──────────┐ ┌──────────────┐
│ Full Page │ │Pre-saved │ │ ChromaDB │
│ Content │ │Structure │ │ + Gemini │
│ (JSON) │ │Metadata │ │ Retrieval │
└──────┬───────┘ └────┬─────┘ └──────┬───────┘
│ │ │
└──────────────┴──────────────┘
│
▼
┌──────────────────┐
│ LLM Response │
│ (Gemini 2.5) │
└──────────────────┘

text

---

## 🛠️ Tech Stack

| Component | Technology |
|-----------|-----------|
| **LLM Framework** | LangChain |
| **Language Model** | Google Gemini 2.5 Flash |
| **Vector Database** | ChromaDB |
| **Embeddings** | HuggingFace (sentence-transformers/all-MiniLM-L6-v2) |
| **PDF Processing** | PyPDFLoader |
| **Frontend** | Streamlit |
| **Language** | Python 3.10+ |

---

## 🚀 Quick Start

### Prerequisites

- Python 3.10 or higher
- Google Gemini API Key ([Get one here](https://makersuite.google.com/app/apikey))
- 4GB+ RAM recommended

### Installation

1. **Clone the repository**
git clone https://github.com/yourusername/universal-pdf-qa.git
cd universal-pdf-qa

text

2. **Create virtual environment**
python -m venv venv

Windows
venv\Scripts\activate

macOS/Linux
source venv/bin/activate

text

3. **Install dependencies**
pip install -r requirements.txt

text

4. **Set up environment variables**

Create a `.env` file in the root directory:
GEMINI_API_KEY=your_gemini_api_key_here

text

5. **Run the application**
streamlit run app.py

text

6. **Open in browser**
http://localhost:8501

text

---

## 📦 Dependencies

Create a `requirements.txt` file with the following:

streamlit>=1.30.0
langchain>=0.1.0
langchain-community>=0.0.20
langchain-google-genai>=0.0.6
langchain-huggingface>=0.0.1
langchain-core>=0.1.0
chromadb>=0.4.22
pypdf>=3.17.0
python-dotenv>=1.0.0
sentence-transformers>=2.2.2

text

---

## 💡 Usage Examples

### 1. Page-Specific Queries
User: "What is on page 55?"
User: "Show me page 23 content"
User: "What does page 10 say about neural networks?"

text
→ Returns full page content with LLM analysis

### 2. Structure Queries
User: "How many chapters are in this document?"
User: "List all chapters"
User: "What is the table of contents?"

text
→ Returns pre-extracted document structure

### 3. Semantic Queries
User: "Explain the concept of attention mechanisms"
User: "What are the main monetization strategies discussed?"
User: "Compare supervised and unsupervised learning"

text
→ Uses vector similarity search + RAG

---

## 📂 Project Structure

universal-pdf-qa/
│
├── app.py # Main Streamlit application
├── requirements.txt # Python dependencies
├── .env # Environment variables (create this)
├── .gitignore # Git ignore file
│
├── data/ # Temporary PDF storage
│ └── temp_input.pdf
│
├── vector_stores/ # Cached embeddings & metadata
│ ├── <file_hash>/ # Vector database per PDF
│ ├── <file_hash>_structure.txt
│ └── <file_hash>_pages.txt
│
├── demo/ # Demo assets
│ ├── demo.gif
│ └── screenshots/
│
└── README.md # This file

text

---

## 🔍 How It Works

### 1. Document Processing Pipeline

PDF Upload → PyPDFLoader → Page Extraction
│
┌─────────────┼─────────────┐
│ │ │
▼ ▼ ▼
Full Pages Structure Text Chunks
Storage Extraction (1000 chars)
(JSON) (Regex) │
▼
Embeddings
(HuggingFace)
│
▼
ChromaDB

text

### 2. Query Routing Logic

def detect_query_type(query: str) -> str:
# Page patterns: "page 55", "on page 23"
if re.search(r'page\s+(\d+)', query):
return "page:<number>"

text
# Structure keywords: "how many chapters", "list chapters"
elif any(keyword in query for keyword in structure_keywords):
    return "structure"

# Default: semantic search
else:
    return "semantic"
text

### 3. Response Generation

**For Page Queries:**
- Retrieves full page content from JSON storage
- Sends complete page + question to LLM
- Returns detailed analysis

**For Structure Queries:**
- Accesses pre-extracted metadata
- Formats chapter/section information
- Returns structured outline

**For Semantic Queries:**
- Performs MMR vector search (k=10, fetch_k=25)
- Retrieves relevant chunks
- Generates answer using RAG chain

---

## 🎨 Screenshots

### Main Interface
![Main UI](demo/screenshots/main-interface.png)

### Page Query Example
![Page Query](demo/screenshots/page-query.png)

### Structure Query Example
![Structure Query](demo/screenshots/structure-query.png)

### Semantic Search
![Semantic Search](demo/screenshots/semantic-search.png)

---

## ⚙️ Configuration

### Embedding Model
Change in `app.py`:
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2" # Fast & efficient

Alternative: "sentence-transformers/all-mpnet-base-v2" # More accurate
text

### Chunking Strategy
Modify text splitting:
splitter = RecursiveCharacterTextSplitter(
chunk_size=1000, # Adjust chunk size
chunk_overlap=200, # Adjust overlap
separators=["\n\n", "\n", ". ", " ", ""]
)

text

### LLM Parameters
Adjust temperature and model:
llm = ChatGoogleGenerativeAI(
model="gemini-2.5-flash", # or "gemini-pro"
temperature=0.2, # 0 = deterministic, 1 = creative
)

text

---

## 🧪 Testing

### Test with Sample PDFs

1. **Academic Papers** - Tests structure extraction and semantic search
2. **Technical Documentation** - Tests page-specific queries
3. **Books** - Tests chapter detection and outline generation

### Example Test Queries

Upload a PDF, then try:
"What is on page 1?"

"How many chapters does this document have?"

"Explain the methodology discussed in the paper"

"Show me page 15"

"List all chapter titles"

text

---

## 🚧 Roadmap

- [ ] Support for multiple file formats (DOCX, TXT, HTML)
- [ ] Multi-language support
- [ ] Image extraction from PDFs
- [ ] Table extraction and processing
- [ ] Export conversation history
- [ ] User authentication
- [ ] Cloud deployment (AWS/GCP)
- [ ] REST API endpoint
- [ ] Batch processing multiple PDFs
- [ ] Custom prompt templates

---

## 🤝 Contributing

Contributions are welcome! Here's how you can help:

1. **Fork the repository**
2. **Create a feature branch**
git checkout -b feature/AmazingFeature

text
3. **Commit your changes**
git commit -m 'Add some AmazingFeature'

text
4. **Push to the branch**
git push origin feature/AmazingFeature

text
5. **Open a Pull Request**

### Reporting Bugs

Open an issue with:
- Clear description
- Steps to reproduce
- Expected vs actual behavior
- System info (OS, Python version)

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

MIT License

Copyright (c) 2025 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction...

text

---

## 🙏 Acknowledgments

- **LangChain** - For the incredible RAG framework
- **Google AI** - For Gemini API access
- **HuggingFace** - For open-source embeddings
- **Streamlit** - For rapid UI development
- **ChromaDB** - For efficient vector storage

---

## 📞 Contact

**Your Name** - [Your Location]

[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/yourprofile)
[![GitHub](https://img.shields.io/badge/GitHub-100000?style=for-the-badge&logo=github&logoColor=white)](https://github.com/yourusername)
[![Email](https://img.shields.io/badge/Email-D14836?style=for-the-badge&logo=gmail&logoColor=white)](mailto:your.email@example.com)

**Project Link:** [https://github.com/yourusername/universal-pdf-qa](https://github.com/yourusername/universal-pdf-qa)

---

## 📊 Project Stats

![GitHub stars](https://img.shields.io/github/stars/yourusername/universal-pdf-qa?style=social)
![GitHub forks](https://img.shields.io/github/forks/yourusername/universal-pdf-qa?style=social)
![GitHub issues](https://img.shields.io/github/issues/yourusername/universal-pdf-qa)
![GitHub pull requests](https://img.shields.io/github/issues-pr/yourusername/universal-pdf-qa)

---

<div align="center">

**⭐ Star this repo if you find it helpful!**

Made with ❤️ and lots of ☕

</div>
📝 Additional Files to Create
1. .gitignore
text
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
venv/
env/
ENV/

# Environment
.env
.env.local

# Data directories
data/
vector_stores/
*.pdf

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Streamlit
.streamlit/secrets.toml
2. LICENSE (MIT License)
text
MIT License

Copyright (c) 2025 [Your Name]

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
3. CONTRIBUTING.md
text
# Contributing to Universal PDF Q&A

Thank you for considering contributing to this project!

## How to Contribute

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## Code Style

- Follow PEP 8 guidelines
- Add docstrings to functions
- Write descriptive commit messages
- Add comments for complex logic

## Reporting Bugs

Include:
- OS and Python version
- Steps to reproduce
- Expected behavior
- Actual behavior
- Error messages/logs