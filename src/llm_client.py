"""
LLM Integration Module
Provides language model capabilities using Google Gemini.
"""

import os
from typing import Optional
from pathlib import Path

# Load environment variables from .env file
from dotenv import load_dotenv
load_dotenv()

import google.generativeai as genai


class LLMClient:
    """Client for interacting with Google Gemini LLM."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "gemma-3-27b-it"):
        """
        Initialize the LLM client.
        
        Args:
            api_key: Google API key. If not provided, reads from GOOGLE_API_KEY env var.
            model: Gemini model to use. Default is gemini-1.5-flash (free tier).
        """
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY")
        
        if not self.api_key:
            raise ValueError(
                "Google API key not found. Please set GOOGLE_API_KEY environment variable "
                "or pass api_key parameter.\n"
                "Get your free API key at: https://makersuite.google.com/app/apikey"
            )
        
        genai.configure(api_key=self.api_key)
        self.model = genai.GenerativeModel(model)
        self.model_name = model
    
    def generate(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.3,
        max_tokens: int = 2048
    ) -> str:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: The user prompt
            system_instruction: Optional system instruction for context
            temperature: Sampling temperature (0-1). Lower = more deterministic.
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated text response
        """
        # Combine system instruction with prompt if provided
        if system_instruction:
            full_prompt = f"{system_instruction}\n\n{prompt}"
        else:
            full_prompt = prompt
        
        # Configure generation parameters
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            max_output_tokens=max_tokens
        )
        
        try:
            response = self.model.generate_content(
                full_prompt,
                generation_config=generation_config
            )
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    def generate_with_context(
        self,
        query: str,
        context: str,
        task_type: str = "answer"
    ) -> str:
        """
        Generate a response with regulatory context.
        
        Args:
            query: User's question
            context: Retrieved regulatory content
            task_type: Type of task (answer, summarize, compliance_check, deviation)
            
        Returns:
            Generated response grounded in context
        """
        system_prompts = {
            "answer": """You are a Regulatory Compliance Expert for pharmaceutical CMC (Chemistry, Manufacturing & Controls).
Your role is to answer questions about FDA, ICH, and USP regulatory requirements.

CRITICAL RULES:
1. ONLY use information from the provided regulatory context
2. Do NOT invent or hallucinate any requirements
3. Always cite the source document for each statement
4. If the context doesn't contain the answer, say "The provided regulatory documents do not contain specific information about this."
5. Be precise and professional in your responses""",

            "summarize": """You are a Regulatory Documentation Specialist.
Summarize the provided regulatory content into clear, concise bullet points.

RULES:
1. Extract key requirements and specifications
2. Organize by topic/section
3. Cite source documents
4. Use precise regulatory language
5. Be concise but complete""",

            "compliance_check": """You are a CMC Compliance Auditor for pharmaceutical products.
Compare the provided CMC content against regulatory requirements.

RULES:
1. Identify what is REQUIRED vs what is PROVIDED
2. Flag any missing required information
3. Note any discrepancies or deviations
4. Be thorough but fair in assessment
5. Cite regulatory sources for each requirement""",

            "deviation": """You are a Regulatory Deviation Analyst.
Analyze compliance gaps and classify deviations.

For each deviation, provide:
- Severity: Critical (approval blocking) / Major (must correct) / Minor (formatting)
- CMC Section reference
- Description of the issue
- Regulatory citation
- Impact on approval
- Corrective recommendation

Be thorough and cite all sources."""
        }
        
        system_instruction = system_prompts.get(task_type, system_prompts["answer"])
        
        prompt = f"""## Regulatory Context
{context}

## Question/Task
{query}

## Response
Provide a comprehensive response based ONLY on the regulatory context above."""
        
        return self.generate(prompt, system_instruction=system_instruction, temperature=0.2)


# Singleton instance for convenience
_llm_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    """Get or create the LLM client singleton."""
    global _llm_client
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client


if __name__ == "__main__":
    # Test the LLM client
    try:
        client = LLMClient()
        print(f"LLM Client initialized with model: {client.model_name}")
        
        # Test generation
        response = client.generate("What is the purpose of ICH Q1A?")
        print(f"\nTest response:\n{response[:500]}...")
        
    except ValueError as e:
        print(f"Configuration error: {e}")
