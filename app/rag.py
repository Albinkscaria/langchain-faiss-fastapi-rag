from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable, List

import pandas as pd
import re
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain.prompts import ChatPromptTemplate
from langchain.schema import BaseRetriever, Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq

from .config import Settings

logger = logging.getLogger(__name__)


def load_pdf_documents(pdf_dir: Path) -> List[Document]:
    """Load every PDF in the directory with PyPDF, falling back to PyMuPDF."""
    documents: List[Document] = []
    for pdf_path in sorted(pdf_dir.glob("*.pdf")):
        loader = PyPDFLoader(str(pdf_path))
        try:
            documents.extend(loader.load())
            logger.info("Loaded %s with PyPDF", pdf_path.name)
            continue
        except Exception as err:  # noqa: BLE001
            logger.warning("PyPDF failed for %s (%s). Falling back to PyMuPDF.", pdf_path.name, err)

        mupdf_loader = PyMuPDFLoader(str(pdf_path))
        documents.extend(mupdf_loader.load())
        logger.info("Loaded %s with PyMuPDF", pdf_path.name)
    return documents


def load_tabular_documents(tabular_dir: Path) -> List[Document]:
    """Load CSV/Excel files and convert each row into a text Document with rich metadata."""
    documents: List[Document] = []
    if not tabular_dir.exists():
        return documents

    # CSV files
    for csv_path in sorted(tabular_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        for idx, row in df.iterrows():
            parts = [f"{col}: {row[col]}" for col in df.columns]
            text = "; ".join(parts)
            # Store column values in metadata for efficient filtering
            metadata = {
                "source": str(csv_path),
                "row": int(idx),
                "doc_type": "tabular",  # Mark as tabular data
            }
            # Add each column value to metadata (normalized for case-insensitive matching)
            for col in df.columns:
                value = str(row[col]).strip() if pd.notna(row[col]) else ""
                if value:
                    # Store both original and normalized versions
                    metadata[f"col_{col.lower()}"] = value
                    metadata[f"col_{col.lower()}_lower"] = value.lower()
            documents.append(Document(page_content=text, metadata=metadata))
        logger.info("Loaded %s rows from %s", len(df), csv_path.name)

    # Excel files
    for excel_path in sorted(list(tabular_dir.glob("*.xlsx")) + list(tabular_dir.glob("*.xls"))):
        df = pd.read_excel(excel_path)
        for idx, row in df.iterrows():
            parts = [f"{col}: {row[col]}" for col in df.columns]
            text = "; ".join(parts)
            metadata = {
                "source": str(excel_path),
                "row": int(idx),
                "doc_type": "tabular",
            }
            for col in df.columns:
                value = str(row[col]).strip() if pd.notna(row[col]) else ""
                if value:
                    metadata[f"col_{col.lower()}"] = value
                    metadata[f"col_{col.lower()}_lower"] = value.lower()
            documents.append(Document(page_content=text, metadata=metadata))
        logger.info("Loaded %s rows from %s", len(df), excel_path.name)

    return documents


class SmartRetriever(BaseRetriever):
    """Retriever that intelligently handles counting, enumeration, aggregation, and regular questions."""

    def __init__(self, vector_store: FAISS, base_k: int, is_counting: bool = False, is_enumeration: bool = False, is_aggregation: bool = False, question: str = ""):
        super().__init__()
        # Use __dict__ to bypass Pydantic validation
        self.__dict__["vector_store"] = vector_store
        self.__dict__["base_k"] = base_k
        self.__dict__["is_counting"] = is_counting
        self.__dict__["is_enumeration"] = is_enumeration
        self.__dict__["is_aggregation"] = is_aggregation
        self.__dict__["question"] = question.lower()

    def _get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve documents with smart handling for different question types."""
        vector_store = self.__dict__["vector_store"]
        base_k = self.__dict__["base_k"]
        is_counting = self.__dict__["is_counting"]
        is_enumeration = self.__dict__["is_enumeration"]
        is_aggregation = self.__dict__["is_aggregation"]
        question = self.__dict__["question"]
        
        if is_aggregation:
            # For aggregation questions (max/min/highest/lowest), retrieve ALL documents
            # We need the full dataset to find the true maximum/minimum
            try:
                # Try to get all documents from the vector store
                # Use a very large k value to get as many as possible
                k = 10000  # Very large number to get all documents
                logger.info("Aggregation question detected - retrieving ALL documents (k=%d)", k)
                docs = vector_store.similarity_search(query, k=k)
                logger.info("Retrieved %d documents for aggregation analysis", len(docs))
            except Exception as e:
                logger.warning("Could not retrieve all documents, using large subset: %s", e)
                # Fallback to large subset
                docs = vector_store.similarity_search(query, k=min(2000, base_k * 100))
            
            return docs
        elif is_counting or is_enumeration:
            # For counting/enumeration questions, retrieve MANY documents
            # MapReduce batch processing will handle token limits, so we can retrieve more
            # Check if it's a location-based query (needs more documents)
            is_location_query = any(
                term in question.lower()
                for term in ["bangalore", "bengaluru", "mumbai", "delhi", "chennai", "hyderabad", "pune", "kolkata", "area", "location", "city"]
            )
            
            if is_location_query:
                # For location queries, retrieve even more to ensure we get all matches
                k = min(1000, max(500, base_k * 50))  # Much larger retrieval for location queries
                logger.info("Location-based query detected - retrieving k=%d documents", k)
            else:
                k = min(300, max(100, base_k * 15))  # Standard retrieval for other queries
            
            question_type = "counting" if is_counting else "enumeration"
            logger.info("%s question detected - retrieving k=%d documents (will process in batches)", question_type, k)
            docs = vector_store.similarity_search(query, k=k)
            
            # Post-filter: if question mentions specific status/type/location, filter documents
            # This helps ensure we get ALL matching items
            filter_term = self._extract_filter_term(question)
            location_term = self._extract_location_term(question)
            
            if filter_term or location_term:
                filtered_docs = []
                for doc in docs:
                    matches = True
                    content_lower = doc.page_content.lower()
                    
                    # Check filter term (status, type, etc.)
                    if filter_term:
                        filter_match = filter_term in content_lower
                        if not filter_match:
                            # Check metadata
                            filter_match = any(
                                isinstance(value, str) and filter_term in value.lower()
                                for key, value in doc.metadata.items()
                            )
                        if not filter_match:
                            matches = False
                    
                    # Check location term
                    if location_term and matches:
                        location_match = location_term in content_lower
                        if not location_match:
                            # Check metadata
                            location_match = any(
                                isinstance(value, str) and location_term in value.lower()
                                for key, value in doc.metadata.items()
                            )
                        if not location_match:
                            matches = False
                    
                    if matches:
                        filtered_docs.append(doc)
                
                if filtered_docs:
                    logger.info("Post-filtered to %d documents matching criteria", len(filtered_docs))
                    docs = filtered_docs
            
            return docs
        else:
            # Regular questions use normal retrieval
            return vector_store.similarity_search(query, k=base_k)

    def _extract_filter_term(self, question: str) -> str | None:
        """Extract key filter term from counting question (e.g., 'sold', 'rent', etc.)."""
        # Common patterns: "how many X are Y?" -> extract Y
        patterns = [
            r"how many.*?are\s+(\w+)",
            r"how many.*?(\w+)\s+properties",
            r"count.*?(\w+)",
            r"total.*?(\w+)",
        ]
        for pattern in patterns:
            match = re.search(pattern, question)
            if match:
                term = match.group(1).strip()
                # Skip common words
                if term not in ["there", "the", "in", "on", "at", "for", "with"]:
                    return term
        return None

    def _extract_location_term(self, question: str) -> str | None:
        """Extract location term from question (e.g., 'bangalore', 'mumbai', etc.)."""
        question_lower = question.lower()
        
        # Common city names
        cities = [
            "bangalore", "bengaluru", "mumbai", "delhi", "chennai", "hyderabad",
            "pune", "kolkata", "ahmedabad", "jaipur", "surat", "lucknow", "kanpur",
            "nagpur", "indore", "thane", "bhopal", "visakhapatnam", "patna", "vadodara"
        ]
        
        for city in cities:
            if city in question_lower:
                return city
        
        # Try to extract location from patterns
        patterns = [
            r"(?:in|at|from|located in|area|city|location)[\s:]+([A-Za-z\s]+?)(?:[,\s]|$|property|properties)",
            r"([A-Za-z\s]+?)\s+(?:area|city|location)",
        ]
        
        for pattern in patterns:
            match = re.search(pattern, question_lower)
            if match:
                term = match.group(1).strip()
                if len(term) > 2 and term not in ["the", "for", "with", "are", "is"]:
                    return term
        
        return None

    async def _aget_relevant_documents(self, query: str) -> List[Document]:
        """Async version - not used but required by interface."""
        return self._get_relevant_documents(query)


def chunk_documents(documents: Iterable[Document], *, settings: Settings) -> List[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(list(documents))


def build_faiss_store(chunks: Iterable[Document], *, settings: Settings) -> Path:
    # Local embedding model (no API key needed)
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vector_store = FAISS.from_documents(list(chunks), embedding=embeddings)
    settings.vector_dir.mkdir(parents=True, exist_ok=True)
    vector_store.save_local(str(settings.vector_dir))
    return settings.vector_dir


class RAGService:
    """Wrapper around LangChain retrieval + generation stack."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._vector_store = None
        self._retrieval_chain = None

    def _load_vector_store(self) -> FAISS:
        if self._vector_store is None:
            embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
            self._vector_store = FAISS.load_local(
                str(self.settings.vector_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
        return self._vector_store

    def _is_counting_question(self, question: str) -> bool:
        """Detect if question is asking for counts/aggregations."""
        counting_keywords = [
            "how many",
            "count",
            "total",
            "number of",
            "how much",
            "quantity",
            "amount",
            "sum",
            "aggregate",
        ]
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in counting_keywords)

    def _is_enumeration_question(self, question: str) -> bool:
        """Detect if question is asking to list/enumerate categories/types."""
        enum_keywords = [
            "what are",
            "list",
            "enumerate",
            "different types",
            "different kinds",
            "different categories",
            "all types",
            "all kinds",
            "all categories",
            "types of",
            "kinds of",
            "categories of",
            "what types",
            "what kinds",
        ]
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in enum_keywords)

    def _is_aggregation_question(self, question: str) -> bool:
        """Detect if question is asking for max/min/highest/lowest/average aggregations."""
        aggregation_keywords = [
            "highest",
            "lowest",
            "maximum",
            "minimum",
            "max",
            "min",
            "largest",
            "smallest",
            "biggest",
            "top",
            "bottom",
            "average",
            "avg",
            "mean",
            "most expensive",
            "cheapest",
            "most",
            "least",
        ]
        question_lower = question.lower()
        return any(keyword in question_lower for keyword in aggregation_keywords)

    def _is_combined_enumeration_counting(self, question: str) -> bool:
        """Detect if question asks for types/categories AND their counts (e.g., 'different types and their count')."""
        question_lower = question.lower()
        
        # Check for explicit combined patterns first (most reliable)
        combined_patterns = [
            r"types?\s+(?:and|with)\s+(?:their\s+)?(?:count|number)",
            r"kinds?\s+(?:and|with)\s+(?:their\s+)?(?:count|number)",
            r"categories?\s+(?:and|with)\s+(?:their\s+)?(?:count|number)",
            r"different\s+\w+\s+and\s+(?:their\s+)?(?:count|number)",
            r"what\s+are\s+the\s+different\s+\w+\s+and\s+(?:their\s+)?(?:count|number)",
            r"list\s+\w+\s+and\s+(?:their\s+)?(?:count|number)",
            r"types?\s+.*?\s+count",
            r"kinds?\s+.*?\s+count",
        ]
        
        has_combined_pattern = any(re.search(pattern, question_lower) for pattern in combined_patterns)
        
        # Also check if it has both enumeration and counting indicators
        has_enumeration = self._is_enumeration_question(question)
        has_counting = any(
            kw in question_lower
            for kw in ["count", "how many", "number of", "total", "and their", "with count", "and count"]
        )
        
        # If both are present AND question mentions "types" or "kinds" or "categories", it's likely combined
        if has_enumeration and has_counting:
            if any(kw in question_lower for kw in ["type", "kind", "category", "different"]):
                return True
        
        # IMPORTANT: If asking for types/kinds in a specific location, assume they want counts too
        # This handles questions like "what are the property types in Bangalore"
        has_location = any(
            loc in question_lower
            for loc in ["bangalore", "bengaluru", "mumbai", "delhi", "chennai", "hyderabad", "pune", " in ", " at ", " from "]
        )
        has_type_enumeration = any(
            kw in question_lower
            for kw in ["types", "kinds", "categories", "different types", "different kinds", "what are", "list", "property type"]
        )
        has_property_context = "property" in question_lower
        
        # If asking for types in a location OR asking about property types, treat as combined (user likely wants counts)
        if (has_type_enumeration and has_location) or (has_property_context and has_type_enumeration):
            logger.info("Detected type enumeration with location/property context - treating as combined question")
            return True
        
        return has_combined_pattern

    def _extract_numeric_values(self, documents: List[Document], question: str) -> tuple[str, float | None]:
        """Programmatically extract max/min values from documents for aggregation questions."""
        import re
        
        # Extract what field we're looking for (price, cost, amount, etc.)
        question_lower = question.lower()
        field_keywords = {
            "price": ["price", "cost", "amount", "value", "worth"],
            "area": ["area", "size", "sqft", "square feet"],
            "bedroom": ["bedroom", "bed", "beds"],
            "bathroom": ["bathroom", "bath", "baths"],
        }
        
        target_field = None
        for field, keywords in field_keywords.items():
            if any(kw in question_lower for kw in keywords):
                target_field = field
                break
        
        # Determine if we want max or min
        is_max = any(kw in question_lower for kw in ["highest", "maximum", "max", "largest", "biggest", "top", "most expensive", "most"])
        is_min = any(kw in question_lower for kw in ["lowest", "minimum", "min", "smallest", "cheapest", "least"])
        is_avg = any(kw in question_lower for kw in ["average", "avg", "mean"])
        
        values = []
        matching_docs = []
        
        for doc in documents:
            # Try to extract numeric values from document content
            # Look for patterns like "price: 50000", "Price: $50,000", etc.
            content = doc.page_content
            
            # Try metadata first (if it's tabular data)
            if doc.metadata.get("doc_type") == "tabular":
                # Check metadata for price-related fields
                for key, value in doc.metadata.items():
                    if target_field and target_field in key.lower():
                        try:
                            # Try to extract number from value
                            num_str = re.sub(r'[^\d.]', '', str(value))
                            if num_str:
                                num_val = float(num_str)
                                values.append(num_val)
                                matching_docs.append((doc, num_val, value))
                        except (ValueError, AttributeError):
                            pass
            
            # Also search in content text
            # Pattern: "price: 50000" or "Price: $50,000" or "amount: 100000"
            if target_field:
                patterns = [
                    rf"{target_field}[:]\s*\$?([\d,]+\.?\d*)",
                    rf"{target_field}[:]\s*([\d,]+\.?\d*)",
                ]
            else:
                patterns = []
            
            # Also try generic number patterns (look for large numbers that might be prices/amounts)
            patterns.append(r"(\d{1,3}(?:,\d{3})*(?:\.\d+)?)")
            
            for pattern in patterns:
                matches = re.findall(pattern, content, re.IGNORECASE)
                for match in matches:
                    try:
                        num_str = match.replace(',', '') if isinstance(match, str) else str(match).replace(',', '')
                        num_val = float(num_str)
                        # Filter: only consider reasonable values (not too small, not too large)
                        if 1 <= num_val <= 1e15:  # Reasonable range
                            values.append(num_val)
                            matching_docs.append((doc, num_val, content[:100]))
                            break
                    except (ValueError, AttributeError):
                        continue
        
        if not values:
            return None, None
        
        # Calculate result
        if is_max:
            max_val = max(values)
            max_idx = values.index(max_val)
            result_doc, result_val, result_text = matching_docs[max_idx]
            return f"Maximum value found: {result_val} (from: {result_text[:50]}...)", max_val
        elif is_min:
            min_val = min(values)
            min_idx = values.index(min_val)
            result_doc, result_val, result_text = matching_docs[min_idx]
            return f"Minimum value found: {result_val} (from: {result_text[:50]}...)", min_val
        elif is_avg:
            avg_val = sum(values) / len(values)
            return f"Average value: {avg_val:.2f} (from {len(values)} records)", avg_val
        else:
            # Default to max if unclear
            max_val = max(values)
            max_idx = values.index(max_val)
            result_doc, result_val, result_text = matching_docs[max_idx]
            return f"Value found: {result_val} (from: {result_text[:50]}...)", max_val

    def _count_matching_items(self, docs: List[Document], question: str) -> int:
        """Programmatically count items matching the question criteria."""
        import re
        question_lower = question.lower()
        
        # Extract location terms (handle variations like bangalore/bengaluru)
        location_terms = []
        
        # Handle common city name variations
        city_variations = {
            "bangalore": ["bangalore", "bengaluru", "blr"],
            "mumbai": ["mumbai", "bombay"],
            "chennai": ["chennai", "madras"],
        }
        
        for city_key, variations in city_variations.items():
            if any(var in question_lower for var in variations):
                location_terms.extend(variations)
        
        # Also try to extract from patterns
        if not location_terms:
            location_patterns = [
                r"(?:in|at|from|located in|area|city|location)[\s:]+([A-Za-z\s]+?)(?:[,\s]|$|property|properties)",
                r"([A-Za-z\s]+?)\s+(?:area|city|location)",
            ]
            for pattern in location_patterns:
                matches = re.findall(pattern, question_lower)
                if matches:
                    location_terms.extend([m.strip() for m in matches if len(m.strip()) > 2])
        
        # Extract status/type from question
        status_terms = []
        if "sold" in question_lower:
            status_terms.append("sold")
        if "rent" in question_lower or "for rent" in question_lower:
            status_terms.append("rent")
        if "sale" in question_lower or "for sale" in question_lower:
            status_terms.append("sale")
        
        count = 0
        for doc in docs:
            content_lower = doc.page_content.lower()
            matches = True
            
            # Check location match (more flexible matching)
            if location_terms:
                location_match = False
                # Check content
                for term in location_terms:
                    if term in content_lower:
                        location_match = True
                        break
                
                # Check metadata if not found in content
                if not location_match:
                    for key, value in doc.metadata.items():
                        if isinstance(value, str):
                            value_lower = value.lower()
                            for term in location_terms:
                                if term in value_lower:
                                    location_match = True
                                    break
                        if location_match:
                            break
                
                if not location_match:
                    matches = False
            
            # Check status match
            if status_terms and matches:
                status_match = any(term in content_lower for term in status_terms)
                if not status_match:
                    status_match = any(
                        isinstance(value, str) and term in value.lower()
                        for key, value in doc.metadata.items()
                        for term in status_terms
                    )
                if not status_match:
                    matches = False
            
            if matches:
                count += 1
        
        return count

    def _extract_types_and_counts(self, documents: List[Document], question: str) -> dict[str, int]:
        """Extract distinct types/categories and their counts from documents, with optional location filter."""
        import re
        from collections import defaultdict
        
        question_lower = question.lower()
        
        # Extract location filter if present
        location_terms = []
        city_variations = {
            "bangalore": ["bangalore", "bengaluru", "blr"],
            "mumbai": ["mumbai", "bombay"],
            "chennai": ["chennai", "madras"],
        }
        
        for city_key, variations in city_variations.items():
            if any(var in question_lower for var in variations):
                location_terms.extend(variations)
        
        if not location_terms:
            location_patterns = [
                r"(?:in|at|from|located in|area|city|location)[\s:]+([A-Za-z\s]+?)(?:[,\s]|$|property|properties)",
            ]
            for pattern in location_patterns:
                matches = re.findall(pattern, question_lower)
                if matches:
                    location_terms.extend([m.strip() for m in matches if len(m.strip()) > 2])
        
        # Determine what type field to extract (property type, status, etc.)
        type_field_keywords = {
            "property type": ["property type", "type", "property_type"],
            "status": ["status", "listing status", "listing_status"],
            "category": ["category", "categories"],
        }
        
        target_field = "property type"  # Default
        for field, keywords in type_field_keywords.items():
            if any(kw in question_lower for kw in keywords):
                target_field = field
                break
        
        type_counts = defaultdict(int)
        
        for doc in documents:
            # Apply location filter if specified
            if location_terms:
                location_match = False
                content_lower = doc.page_content.lower()
                
                for term in location_terms:
                    if term in content_lower:
                        location_match = True
                        break
                
                if not location_match:
                    for key, value in doc.metadata.items():
                        if isinstance(value, str) and any(term in value.lower() for term in location_terms):
                            location_match = True
                            break
                
                if not location_match:
                    continue  # Skip this document if location doesn't match
            
            # Extract type from document - more robust extraction
            doc_type = None
            content = doc.page_content
            
            # Try metadata first (for tabular data)
            if doc.metadata.get("doc_type") == "tabular":
                # Look for type-related metadata keys (more comprehensive)
                for key, value in doc.metadata.items():
                    key_lower = key.lower()
                    # Check for type, property_type, property type, category, etc.
                    if any(kw in key_lower for kw in ["type", "category", "property_type", "propertytype"]):
                        if isinstance(value, str) and value.strip():
                            doc_type = value.strip()
                            break
                
                # If not found in metadata, extract from content
                if not doc_type:
                    # More comprehensive patterns for tabular data
                    patterns = [
                        rf"property\s*type[:]\s*([A-Za-z\s]+?)(?:;|$|,|\n)",
                        rf"type[:]\s*([A-Za-z\s]+?)(?:;|$|,|\n)",
                        rf"category[:]\s*([A-Za-z\s]+?)(?:;|$|,|\n)",
                        rf"property\s*type[:]\s*([A-Za-z\s]+)",
                        rf"type[:]\s*([A-Za-z\s]+)",
                    ]
                    for pattern in patterns:
                        match = re.search(pattern, content, re.IGNORECASE)
                        if match:
                            doc_type = match.group(1).strip()
                            # Clean up common suffixes
                            doc_type = re.sub(r'[;,\n].*$', '', doc_type).strip()
                            if doc_type:
                                break
            
            # If still not found, try more generic patterns
            if not doc_type:
                # Common property types to look for
                common_types = [
                    "independent house", "villa", "apartment", "plot", "commercial",
                    "commercial space", "residential", "land", "house", "flat",
                    "penthouse", "studio", "townhouse", "duplex", "bungalow"
                ]
                
                content_lower = content.lower()
                for prop_type in common_types:
                    # Look for the type in the content (as a standalone word/phrase)
                    pattern = rf'\b{re.escape(prop_type)}\b'
                    if re.search(pattern, content_lower):
                        doc_type = prop_type
                        break
                
                # If still not found, try pattern matching
                if not doc_type:
                    patterns = [
                        rf"{target_field}[:]\s*([A-Za-z\s]+?)(?:[,\s]|$|\.|\n)",
                        rf"type[:]\s*([A-Za-z\s]+?)(?:[,\s]|$|\.|\n)",
                        rf"property\s*type[:]\s*([A-Za-z\s]+?)(?:[,\s]|$|\.|\n)",
                    ]
                    for pattern in patterns:
                        match = re.search(pattern, content, re.IGNORECASE)
                        if match:
                            doc_type = match.group(1).strip()
                            doc_type = re.sub(r'[;,\n].*$', '', doc_type).strip()
                            if doc_type:
                                break
            
            # Normalize and count
            if doc_type:
                # Clean up the type (remove extra whitespace, capitalize properly)
                doc_type = " ".join(doc_type.split()).title()
                # Handle common variations and normalize
                type_normalizations = {
                    "Commercial Space": "Commercial",
                    "Commercialspace": "Commercial",
                    "Commercial Space": "Commercial",
                    "Independenthouse": "Independent House",
                    "Independent House": "Independent House",
                    "Villa": "Villa",
                    "Apartment": "Apartment",
                    "Plot": "Plot",
                    "Residential": "Residential",
                    "Land": "Plot",  # Land often means Plot
                }
                # Try to normalize - check if doc_type matches any key (case-insensitive)
                normalized = False
                for key, standard in type_normalizations.items():
                    if key.lower() == doc_type.lower() or doc_type.lower() in key.lower() or key.lower() in doc_type.lower():
                        doc_type = standard
                        normalized = True
                        break
                
                # If not normalized, keep original but clean it up
                if not normalized:
                    # Remove common suffixes/prefixes
                    doc_type = re.sub(r'\s+(space|property|unit)$', '', doc_type, flags=re.IGNORECASE).strip()
                
                type_counts[doc_type] += 1
            else:
                # If no type found, try one more time with a broader search
                # Look for any capitalized words that might be property types
                words = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', content)
                potential_types = ["Villa", "Apartment", "House", "Plot", "Commercial", "Independent"]
                for word in words:
                    for ptype in potential_types:
                        if ptype.lower() in word.lower() or word.lower() in ptype.lower():
                            doc_type = ptype
                            type_counts[doc_type] += 1
                            break
                    if doc_type:
                        break
                
                if not doc_type:
                    # Count as "Other" if we can't determine type but document matches location
                    type_counts["Other"] = type_counts.get("Other", 0) + 1
        
        logger.info("Extracted %d types with counts: %s", len(type_counts), type_counts)
        return dict(type_counts)

    def _process_batch(self, docs: List[Document], question: str, llm: ChatGroq, batch_num: int, total_batches: int, is_counting: bool = False) -> str:
        """Process a single batch of documents and extract relevant information."""
        # For counting questions, use programmatic counting for accuracy
        if is_counting:
            count = self._count_matching_items(docs, question)
            return str(count)  # Return just the number
        
        # For other questions, use LLM
        MAX_BATCH_CHARS = 4000
        batch_texts = []
        current_chars = 0
        
        for doc in docs:
            doc_text = doc.page_content
            if current_chars + len(doc_text) <= MAX_BATCH_CHARS:
                batch_texts.append(f"Entry: {doc_text}")
                current_chars += len(doc_text)
            else:
                remaining = MAX_BATCH_CHARS - current_chars
                if remaining > 50:
                    batch_texts.append(f"Entry: {doc_text[:remaining]}...")
                break
        
        batch_context = "\n".join(batch_texts)
        
        map_prompt = ChatPromptTemplate.from_messages([
            (
                "system",
                (
                    "You are extracting information from a batch of documents. "
                    "Extract ONLY the relevant information that answers the question.\n\n"
                    "For ENUMERATION questions: List all distinct values/types found in this batch.\n\n"
                    "Be precise and complete. This is batch {batch_num} of {total_batches}."
                ),
            ),
            (
                "human",
                "Question: {question}\n\nBatch documents:\n{context}\n\nExtract relevant information:",
            ),
        ])
        
        try:
            response = llm.invoke(map_prompt.format_messages(
                question=question,
                context=batch_context,
                batch_num=batch_num,
                total_batches=total_batches
            ))
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            logger.warning("Error processing batch %d: %s", batch_num, e)
            return "0" if is_counting else f"Error processing batch {batch_num}"

    def _combine_batch_results(self, batch_results: List[str], question: str, llm: ChatGroq, is_counting: bool, is_enumeration: bool) -> str:
        """Combine results from all batches into final answer."""
        # For counting questions, programmatically add up the numbers
        if is_counting:
            import re
            total = 0
            for result in batch_results:
                # Extract numbers from batch result (handles "12", "found 12", "12 properties", etc.)
                numbers = re.findall(r'\d+', str(result))
                if numbers:
                    # Take the first/largest number found in the result
                    batch_count = max([int(n) for n in numbers])
                    total += batch_count
                    logger.debug("Batch contributed %d to total (now %d)", batch_count, total)
            
            # Format conversational answer
            question_lower = question.lower()
            if "bangalore" in question_lower or "bengaluru" in question_lower:
                return f"Based on analyzing all records in the dataset, there are {total} properties in Bangalore."
            elif "how many" in question_lower:
                # Extract what we're counting
                item_type = "items"
                if "property" in question_lower:
                    item_type = "properties"
                elif "house" in question_lower:
                    item_type = "houses"
                return f"Based on analyzing all records in the dataset, there are {total} {item_type}."
            else:
                return f"Based on analyzing all records in the dataset, there are {total} items matching your criteria."
        
        # For enumeration questions, use LLM to combine
        combined_context = "\n\n".join([f"Batch {i+1}: {result}" for i, result in enumerate(batch_results)])
        
        if is_enumeration:
            system_msg = (
                "You are combining results from multiple batches to provide a complete list.\n\n"
                "CRITICAL INSTRUCTIONS:\n"
                "- Read ALL batch results above\n"
                "- Extract ALL distinct values/types mentioned in each batch\n"
                "- Combine them into ONE complete list with NO duplicates\n"
                "- Present the answer conversationally listing all unique items\n"
                "- Do NOT mention batch numbers or processing details in your answer"
            )
        else:
            system_msg = "Combine the information from all batches into a coherent answer. Do not mention batch processing."
        
        reduce_prompt = ChatPromptTemplate.from_messages([
            ("system", system_msg),
            (
                "human",
                (
                    "Question: {question}\n\n"
                    "Results from all batches:\n{context}\n\n"
                    "Provide the final complete answer (do not mention batches or processing):"
                ),
            ),
        ])
        
        try:
            response = llm.invoke(reduce_prompt.format_messages(
                question=question,
                context=combined_context
            ))
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            logger.error("Error combining batch results: %s", e)
            # Fallback: combine programmatically
            return f"Based on the data, there are {len(batch_results)} batches of results."

    def _process_with_mapreduce(self, documents: List[Document], question: str, is_counting: bool, is_enumeration: bool, is_aggregation: bool = False, is_combined: bool = False) -> dict:
        """Process documents using MapReduce pattern to handle token limits."""
        # For combined enumeration+counting questions OR enumeration with location, use programmatic extraction
        question_lower = question.lower()
        has_location = any(
            loc in question_lower
            for loc in ["bangalore", "bengaluru", "mumbai", "delhi", "chennai", "hyderabad", "pune", " in ", " at "]
        )
        has_type_question = any(
            kw in question_lower
            for kw in ["types", "kinds", "categories", "different types", "different kinds", "what are", "list"]
        )
        
        # If asking for types (even without explicit "and count"), extract types with counts
        # This handles questions like "what are the property types in Bangalore"
        # Also check if counting question mentions types - user likely wants breakdown
        should_extract_types = (
            is_combined or 
            (is_enumeration and has_location and has_type_question) or
            (has_type_question and has_location and "property" in question_lower) or
            (is_counting and has_type_question and has_location)  # Counting + types + location = show breakdown
        )
        
        if should_extract_types:
            logger.info("Extracting types and counts programmatically (combined=%s, enum=%s, location=%s)", 
                       is_combined, is_enumeration, has_location)
            type_counts = self._extract_types_and_counts(documents, question)
            
            if type_counts and len(type_counts) > 0:
                # Format the answer conversationally
                total_items = sum(type_counts.values())
                answer_parts = [f"Based on analyzing all records"]
                
                # Add location context if present
                if "bangalore" in question_lower or "bengaluru" in question_lower:
                    answer_parts.append("in Bangalore")
                elif any(city in question_lower for city in ["mumbai", "delhi", "chennai", "hyderabad", "pune"]):
                    for city in ["mumbai", "delhi", "chennai", "hyderabad", "pune"]:
                        if city in question_lower:
                            answer_parts.append(f"in {city.title()}")
                            break
                
                answer_parts.append(f", there are {len(type_counts)} different property types with a total of {total_items} properties:\n\n")
                
                # Sort by count (descending) for better readability
                sorted_types = sorted(type_counts.items(), key=lambda x: x[1], reverse=True)
                type_list = []
                for prop_type, count in sorted_types:
                    type_list.append(f"- {prop_type}: {count}")
                
                answer = "".join(answer_parts) + "\n".join(type_list)
                logger.info("Successfully extracted %d types with counts: %s", len(type_counts), type_counts)
                return {"answer": answer, "context": documents}
            else:
                logger.warning(
                    "Type extraction returned empty (got %s). Documents processed: %d. "
                    "Falling back to standard processing. Question: %s",
                    type_counts, len(documents), question[:100]
                )
                # If we were supposed to extract types but got nothing, log sample documents for debugging
                if len(documents) > 0:
                    logger.debug("Sample document content: %s", documents[0].page_content[:200])
        
        # For aggregation questions, try programmatic extraction first
        if is_aggregation:
            logger.info("Attempting programmatic extraction for aggregation question")
            result_text, result_value = self._extract_numeric_values(documents, question)
            
            if result_text and result_value is not None:
                # Format a conversational answer
                llm = ChatGroq(
                    groq_api_key=self.settings.groq_api_key,
                    model=self.settings.model_name,
                    temperature=self.settings.temperature,
                )
                
                format_prompt = ChatPromptTemplate.from_messages([
                    (
                        "system",
                        "You are formatting a programmatically extracted result into a natural, conversational answer.",
                    ),
                    (
                        "human",
                        (
                            "Question: {question}\n\n"
                            "Extracted result: {result}\n\n"
                            "Provide a natural, conversational answer based on this result. "
                            "Be specific and mention the actual value found."
                        ),
                    ),
                ])
                
                try:
                    response = llm.invoke(format_prompt.format_messages(
                        question=question,
                        result=result_text
                    ))
                    final_answer = response.content if hasattr(response, 'content') else str(response)
                except Exception as e:
                    logger.warning("Error formatting answer, using raw result: %s", e)
                    final_answer = f"Based on analyzing all {len(documents)} records in the dataset, {result_text}"
                
                return {"answer": final_answer, "context": documents}
            else:
                # Fallback to LLM processing if programmatic extraction fails
                logger.info("Programmatic extraction failed, falling back to LLM processing")
        
        llm = ChatGroq(
            groq_api_key=self.settings.groq_api_key,
            model=self.settings.model_name,
            temperature=self.settings.temperature,
        )
        
        # Split documents into batches of 12 (safe for token limits)
        BATCH_SIZE = 12
        batches = [documents[i:i + BATCH_SIZE] for i in range(0, len(documents), BATCH_SIZE)]
        total_batches = len(batches)
        
        logger.info("Processing %d documents in %d batches (batch size: %d)", len(documents), total_batches, BATCH_SIZE)
        
        # Map phase: process each batch
        batch_results = []
        for i, batch in enumerate(batches, 1):
            logger.info("Processing batch %d/%d (%d documents)", i, total_batches, len(batch))
            result = self._process_batch(batch, question, llm, i, total_batches, is_counting=is_counting)
            batch_results.append(result)
        
        # Reduce phase: combine all batch results
        logger.info("Combining results from %d batches", total_batches)
        final_answer = self._combine_batch_results(batch_results, question, llm, is_counting, is_enumeration)
        
        return {"answer": final_answer, "context": documents}

    def _build_chain(self, is_counting: bool = False, is_enumeration: bool = False, is_aggregation: bool = False, is_combined: bool = False, question: str = ""):
        llm = ChatGroq(
            groq_api_key=self.settings.groq_api_key,
            model=self.settings.model_name,
            temperature=self.settings.temperature,
        )
        
        # Use SmartRetriever for intelligent retrieval
        vector_store = self._load_vector_store()
        retriever = SmartRetriever(
            vector_store=vector_store,
            base_k=self.settings.top_k,
            is_counting=is_counting or is_combined,  # Combined questions need counting retrieval
            is_enumeration=is_enumeration or is_combined,  # Combined questions need enumeration retrieval
            is_aggregation=is_aggregation,
            question=question,
        )
        
        # For counting/enumeration/aggregation/combined questions, use MapReduce pattern
        if is_counting or is_enumeration or is_aggregation or is_combined:
            # Create a custom chain that uses MapReduce
            rag_service = self
            
            class MapReduceChain:
                def __init__(self, retriever, question, rag_service_ref, is_counting, is_enumeration, is_aggregation, is_combined):
                    self.retriever = retriever
                    self.question = question
                    self.rag_service = rag_service_ref
                    self.is_counting = is_counting
                    self.is_enumeration = is_enumeration
                    self.is_aggregation = is_aggregation
                    self.is_combined = is_combined
                
                def invoke(self, inputs: dict) -> dict:
                    query = inputs.get("input", self.question)
                    docs = self.retriever._get_relevant_documents(query)
                    logger.info("Retrieved %d documents for MapReduce processing", len(docs))
                    return self.rag_service._process_with_mapreduce(
                        docs, query, self.is_counting, self.is_enumeration, self.is_aggregation, self.is_combined
                    )
            
            return MapReduceChain(retriever, question, rag_service, is_counting, is_enumeration, is_aggregation, is_combined)
        else:
            # Regular questions use standard Stuff chain
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant that answers using the provided context only."),
                ("human", "Question: {input}\n\nContext:\n{context}"),
            ])
            document_chain = create_stuff_documents_chain(llm, prompt)
            return create_retrieval_chain(retriever, document_chain)

    def ask(self, question: str) -> dict:
        # Detect counting, enumeration, aggregation, and combined questions
        # Check combined FIRST to take precedence
        is_combined = self._is_combined_enumeration_counting(question)
        is_counting = self._is_counting_question(question) and not is_combined
        is_enumeration = self._is_enumeration_question(question) and not is_combined
        is_aggregation = self._is_aggregation_question(question)
        
        # Log detection results for debugging
        logger.info(
            "Question analysis - Combined: %s, Counting: %s, Enumeration: %s, Aggregation: %s",
            is_combined, is_counting, is_enumeration, is_aggregation
        )
        
        chain = self._build_chain(
            is_counting=is_counting,
            is_enumeration=is_enumeration,
            is_aggregation=is_aggregation,
            is_combined=is_combined,
            question=question
        )
        return chain.invoke({"input": question})

