#!/usr/bin/env python3
"""
Jekyll Blog RAG System
A system to index Jekyll blog posts in a vector database and query them using AWS Bedrock Claude.
"""

import os
import re
import json
import boto3
import numpy as np
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import frontmatter
import tiktoken
from sentence_transformers import SentenceTransformer
import faiss
import pickle
from datetime import datetime

@dataclass
class BlogPost:
    """Represents a Jekyll blog post with metadata."""
    title: str
    content: str
    date: Optional[str]
    tags: List[str]
    categories: List[str]
    file_path: str
    url: str
    
class JekyllBlogRAG:
    def __init__(self, 
                 blog_path: str = "/home/madhur/gitpersonal/madhur.github.com",
                 vector_db_path: str = "./vector_db",
                 aws_region: str = "ap-south-1"):
        """
        Initialize the Jekyll Blog RAG system.
        
        Args:
            blog_path: Path to Jekyll site root
            vector_db_path: Path to store vector database files
            aws_region: AWS region for Bedrock
        """
        self.blog_path = Path(blog_path)
        self.vector_db_path = Path(vector_db_path)
        self.aws_region = aws_region
        
        # Initialize components
        self.posts: List[BlogPost] = []
        self.embeddings: Optional[np.ndarray] = None
        self.faiss_index: Optional[faiss.Index] = None
        self.embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Initialize AWS Bedrock client
        self.bedrock_client = boto3.client(
            'bedrock-runtime',
            region_name=self.aws_region
        )
        
        # Create vector DB directory
        self.vector_db_path.mkdir(exist_ok=True)
        
        # Initialize tokenizer for chunking
        self.tokenizer = tiktoken.get_encoding("cl100k_base")
        
    def find_posts(self) -> List[Path]:
        """Find all markdown files that could be blog posts."""
        post_patterns = [
            self.blog_path / "_posts" / "*.md",
            self.blog_path / "_posts" / "*.markdown",
            self.blog_path / "blog" / "*.md",
            self.blog_path / "posts" / "*.md",
        ]
        
        posts = []
        for pattern in post_patterns:
            posts.extend(self.blog_path.glob(str(pattern.relative_to(self.blog_path))))
        
        return posts
    
    def parse_post(self, file_path: Path) -> Optional[BlogPost]:
        """Parse a Jekyll post file and extract metadata and content."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                post = frontmatter.load(f)
            
            # Extract metadata
            title = post.metadata.get('title', file_path.stem)
            date = post.metadata.get('date', '')
            tags = post.metadata.get('tags', [])
            categories = post.metadata.get('categories', [])
            
            # Ensure tags and categories are lists
            if isinstance(tags, str):
                tags = [tag.strip() for tag in tags.split(',')]
            if isinstance(categories, str):
                categories = [cat.strip() for cat in categories.split(',')]
            
            # Generate URL (basic Jekyll URL structure)
            if date:
                try:
                    if isinstance(date, str):
                        date_obj = datetime.strptime(date.split()[0], '%Y-%m-%d')
                    else:
                        date_obj = date
                    url = f"/{date_obj.year:04d}/{date_obj.month:02d}/{date_obj.day:02d}/{file_path.stem}/"
                except:
                    url = f"/posts/{file_path.stem}/"
            else:
                url = f"/posts/{file_path.stem}/"
            
            # Clean content (remove HTML tags and excessive whitespace)
            content = self.clean_content(post.content)
            
            return BlogPost(
                title=title,
                content=content,
                date=str(date) if date else '',
                tags=tags,
                categories=categories,
                file_path=str(file_path),
                url=url
            )
        except Exception as e:
            print(f"Error parsing {file_path}: {e}")
            return None
    
    def clean_content(self, content: str) -> str:
        """Clean markdown content for better indexing."""
        # Remove HTML tags
        content = re.sub(r'<[^>]+>', '', content)
        
        # Remove markdown syntax but keep the text
        content = re.sub(r'!\[.*?\]\(.*?\)', '', content)  # Images
        content = re.sub(r'\[([^\]]+)\]\([^\)]+\)', r'\1', content)  # Links
        content = re.sub(r'`([^`]+)`', r'\1', content)  # Inline code
        content = re.sub(r'```.*?```', '', content, flags=re.DOTALL)  # Code blocks
        content = re.sub(r'#+\s*', '', content)  # Headers
        content = re.sub(r'[*_]{1,2}([^*_]+)[*_]{1,2}', r'\1', content)  # Bold/italic
        
        # Clean up whitespace
        content = re.sub(r'\n\s*\n', '\n\n', content)
        content = re.sub(r' +', ' ', content)
        
        return content.strip()
    
    def chunk_content(self, content: str, max_tokens: int = 500, overlap: int = 50) -> List[str]:
        """Split content into overlapping chunks."""
        tokens = self.tokenizer.encode(content)
        chunks = []
        
        start = 0
        while start < len(tokens):
            end = min(start + max_tokens, len(tokens))
            chunk_tokens = tokens[start:end]
            chunk_text = self.tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)
            
            if end == len(tokens):
                break
            start = end - overlap
        
        return chunks
    
    def load_posts(self) -> None:
        """Load and parse all blog posts."""
        print("Finding blog posts...")
        post_files = self.find_posts()
        print(f"Found {len(post_files)} potential post files")
        
        self.posts = []
        for file_path in post_files:
            post = self.parse_post(file_path)
            if post and post.content.strip():
                self.posts.append(post)
        
        print(f"Successfully loaded {len(self.posts)} blog posts")
    
    def create_embeddings(self) -> None:
        """Create embeddings for all posts and chunks."""
        if not self.posts:
            raise ValueError("No posts loaded. Call load_posts() first.")
        
        print("Creating embeddings...")
        all_chunks = []
        chunk_metadata = []
        
        for i, post in enumerate(self.posts):
            # Create chunks for the post
            chunks = self.chunk_content(post.content)
            
            for j, chunk in enumerate(chunks):
                # Combine title and chunk for better context
                text_to_embed = f"Title: {post.title}\n\nContent: {chunk}"
                all_chunks.append(text_to_embed)
                
                chunk_metadata.append({
                    'post_index': i,
                    'chunk_index': j,
                    'title': post.title,
                    'url': post.url,
                    'tags': post.tags,
                    'categories': post.categories,
                    'date': post.date
                })
        
        # Generate embeddings
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        embeddings = self.embedding_model.encode(all_chunks, show_progress_bar=True)
        
        # Create FAISS index
        dimension = embeddings.shape[1]
        self.faiss_index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings)
        self.faiss_index.add(embeddings.astype('float32'))
        
        self.embeddings = embeddings
        self.chunk_metadata = chunk_metadata
        
        print(f"Created FAISS index with {self.faiss_index.ntotal} vectors")
    
    def save_index(self) -> None:
        """Save the vector index and metadata to disk."""
        print("Saving vector database...")
        
        # Save FAISS index
        faiss.write_index(self.faiss_index, str(self.vector_db_path / "faiss_index.bin"))
        
        # Save metadata
        with open(self.vector_db_path / "metadata.pkl", 'wb') as f:
            pickle.dump({
                'posts': self.posts,
                'chunk_metadata': self.chunk_metadata,
                'embeddings': self.embeddings
            }, f)
        
        print(f"Vector database saved to {self.vector_db_path}")
    
    def load_index(self) -> bool:
        """Load the vector index and metadata from disk."""
        index_file = self.vector_db_path / "faiss_index.bin"
        metadata_file = self.vector_db_path / "metadata.pkl"
        
        if not index_file.exists() or not metadata_file.exists():
            print("No existing vector database found. Creating new one...")
            return False
        
        try:
            # Load FAISS index
            self.faiss_index = faiss.read_index(str(index_file))
            
            # Load metadata
            with open(metadata_file, 'rb') as f:
                data = pickle.load(f)
                self.posts = data['posts']
                self.chunk_metadata = data['chunk_metadata']
                self.embeddings = data['embeddings']
            
            print(f"Loaded vector database with {len(self.posts)} posts and {len(self.chunk_metadata)} chunks")
            return True
        except Exception as e:
            print(f"Error loading vector database: {e}")
            print("Creating new vector database...")
            return False
    
    def search_similar_chunks(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search for similar chunks to the query."""
        if not self.faiss_index:
            raise ValueError("Vector index not loaded. Call load_index() or create_embeddings() first.")
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        faiss.normalize_L2(query_embedding)
        
        # Search
        scores, indices = self.faiss_index.search(query_embedding.astype('float32'), top_k)
        
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunk_metadata):
                metadata = self.chunk_metadata[idx]
                post = self.posts[metadata['post_index']]
                
                # Get the actual chunk content
                chunks = self.chunk_content(post.content)
                chunk_content = chunks[metadata['chunk_index']] if metadata['chunk_index'] < len(chunks) else ""
                
                results.append({
                    'score': float(score),
                    'title': metadata['title'],
                    'url': metadata['url'],
                    'content': chunk_content,
                    'tags': metadata['tags'],
                    'categories': metadata['categories'],
                    'date': metadata['date']
                })
        
        return results
    
    def query_bedrock_claude(self, prompt: str, context: str) -> str:
        """Query AWS Bedrock Claude with context from blog posts."""
        system_prompt = f"""You are an AI assistant that answers questions based ONLY on the provided blog post content. 

Rules:
1. ONLY use information from the provided blog post excerpts
2. If the blog posts don't contain enough information to answer the question, say so explicitly
3. Always cite which blog post(s) you're referencing by title
4. Do not use any external knowledge beyond what's in the blog posts
5. Be concise but thorough in your responses

Blog post content:
{context}"""

        user_prompt = f"Question: {prompt}\n\nPlease answer based only on the blog post content provided above."
        
        try:
            response = self.bedrock_client.invoke_model(
                modelId='apac.anthropic.claude-3-5-sonnet-20240620-v1:0',  # Latest Claude 3.5 Sonnet
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": 1000,
                    "system": system_prompt,
                    "messages": [
                        {
                            "role": "user",
                            "content": user_prompt
                        }
                    ]
                })
            )
            
            response_body = json.loads(response['body'].read())
            print(response_body)
            return response_body['content'][0]['text']
            
        except Exception as e:
            return f"Error querying Bedrock: {e}"
    
    def ask_question(self, question: str, top_k: int = 5) -> str:
        """Ask a question and get an answer based on blog post content."""
        print(f"Searching for relevant content for: {question}")
        
        # Search for relevant chunks
        results = self.search_similar_chunks(question, top_k)
        print(results)
        
        if not results:
            return "No relevant blog post content found for your question."
        
        # Prepare context from search results
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"Blog Post {i}: \"{result['title']}\"\n"
                f"URL: {result['url']}\n"
                f"Tags: {', '.join(result['tags'])}\n"
                f"Content: {result['content']}\n"
                f"Relevance Score: {result['score']:.3f}\n"
            )
        
        context = "\n" + "-" * 80 + "\n".join(context_parts)
        
        # Query Claude via Bedrock
        print("Querying Claude via Bedrock...")
        answer = self.query_bedrock_claude(question, context)
        
        return answer

def main():
    """Example usage of the Jekyll Blog RAG system."""
    # Initialize the system
    rag = JekyllBlogRAG()
    
    # Try to load existing index, otherwise create new one
    if not rag.load_index():
        print("Creating new vector database...")
        rag.load_posts()
        rag.create_embeddings()
        rag.save_index()
    
    # Interactive query loop
    print("\n" + "="*80)
    print("Jekyll Blog RAG System Ready!")
    print("Ask technical questions about your blog posts.")
    print("Type 'quit' or 'exit' to stop.")
    print("="*80 + "\n")
    
    while True:
        question = input("\nYour question: ").strip()
        
        if question.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not question:
            continue
        
        try:
            answer = rag.ask_question(question)
            print(f"\nAnswer:\n{answer}")
        except Exception as e:
            print(f"Error: {e}")

# Setup and installation instructions
SETUP_INSTRUCTIONS = """
Setup Instructions:

1. Install required packages:
   pip install boto3 sentence-transformers faiss-cpu python-frontmatter tiktoken numpy

2. Configure AWS credentials (choose one method):
   a) AWS CLI: aws configure
   b) Environment variables:
      export AWS_ACCESS_KEY_ID=your_access_key
      export AWS_SECRET_ACCESS_KEY=your_secret_key
   c) IAM role (if running on EC2)

3. Ensure your AWS account has access to Bedrock Claude models in ap-south-1:
   - Go to AWS Bedrock console
   - Request model access for Claude models if not already enabled

4. Update the blog_path in the script to match your Jekyll site location

5. Run the script:
   python jekyll_rag.py

Usage Examples:
- "How do I implement authentication in React?"
- "What are the best practices for database optimization?"
- "Tell me about microservices architecture patterns"
- "How do I handle errors in async JavaScript?"
"""

if __name__ == "__main__":
    print(SETUP_INSTRUCTIONS)
    main()