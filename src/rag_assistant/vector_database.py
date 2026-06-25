"""
Vector Database component for the RAG-Enabled Codebase Documentation Assistant.

This module provides a VectorDatabase class that uses ChromaDB for local storage
of code embeddings with metadata. Supports similarity search and metadata filtering.
"""

import os
import uuid
import base64
import json
from typing import List, Dict, Optional, Any
from pathlib import Path

import chromadb
from chromadb.config import Settings

# Optional encryption support
try:
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC
    ENCRYPTION_AVAILABLE = True
except ImportError:
    ENCRYPTION_AVAILABLE = False

from .models import CodeChunk


class DatabaseConnectionError(Exception):
    """Raised when vector database connection fails."""
    pass


class VectorDatabase:
    """
    Local vector database using ChromaDB for storing and retrieving code embeddings.
    
    This class provides a FREE local vector storage solution with no cloud costs.
    All data is persisted to disk and can be reloaded on restart.
    
    Attributes:
        client: ChromaDB client instance
        collection: ChromaDB collection for storing code chunks
        persist_directory: Directory path for data persistence
    """
    
    def __init__(self, persist_directory: str = "./chroma_db", encryption_key: Optional[str] = None):
        """
        Initialize ChromaDB with local persistence directory and optional encryption.
        
        Args:
            persist_directory: Directory path for persisting vector data locally
            encryption_key: Optional encryption key for data at rest (base64 encoded)
            
        Raises:
            DatabaseConnectionError: If ChromaDB initialization fails
        """
        self.persist_directory = Path(persist_directory)
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.encryption_key = encryption_key
        self.encryption_enabled = encryption_key is not None
        
        # Initialize encryption if key provided
        if self.encryption_enabled:
            self._init_encryption(encryption_key)
        
        try:
            # Initialize ChromaDB client with local persistence
            self.client = chromadb.PersistentClient(
                path=str(self.persist_directory),
                settings=Settings(
                    anonymized_telemetry=False,  # Disable telemetry for privacy
                    allow_reset=True
                )
            )
            
            # Get or create collection for code chunks
            collection_name = "code_chunks_encrypted" if self.encryption_enabled else "code_chunks"
            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={
                    "description": "Code chunks with embeddings and metadata",
                    "encrypted": self.encryption_enabled
                }
            )
            
            # Verify zero-cost operation requirements are met
            self.verify_zero_cost_operation()
            
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to initialize ChromaDB: {e}")
    
    def _init_encryption(self, encryption_key: str) -> None:
        """
        Initialize encryption with the provided key.
        
        Args:
            encryption_key: Base64 encoded encryption key or password
            
        Raises:
            ValueError: If encryption is not available or key is invalid
        """
        if not ENCRYPTION_AVAILABLE:
            raise ValueError(
                "Encryption support not available. Install cryptography: pip install cryptography"
            )
        
        try:
            # Try to use key directly if it's a valid Fernet key
            if len(encryption_key) == 44 and encryption_key.endswith('='):
                # Looks like a base64 Fernet key
                try:
                    self.cipher = Fernet(encryption_key.encode())
                    # Test the key by encrypting/decrypting a test string
                    test_data = b"test"
                    encrypted = self.cipher.encrypt(test_data)
                    decrypted = self.cipher.decrypt(encrypted)
                    if decrypted != test_data:
                        raise ValueError("Key validation failed")
                except Exception:
                    raise ValueError("Invalid Fernet key format")
            else:
                # Derive key from password using PBKDF2
                if len(encryption_key) < 8:
                    raise ValueError("Password must be at least 8 characters long")
                
                password = encryption_key.encode()
                salt = b'rag_assistant_salt'  # Fixed salt for consistency
                kdf = PBKDF2HMAC(
                    algorithm=hashes.SHA256(),
                    length=32,
                    salt=salt,
                    iterations=100000,
                )
                key = base64.urlsafe_b64encode(kdf.derive(password))
                self.cipher = Fernet(key)
                
        except Exception as e:
            raise ValueError(f"Invalid encryption key: {e}")
    
    def _encrypt_data(self, data: str) -> str:
        """
        Encrypt string data.
        
        Args:
            data: String data to encrypt
            
        Returns:
            Base64 encoded encrypted data
        """
        if not self.encryption_enabled:
            return data
        
        encrypted = self.cipher.encrypt(data.encode())
        return base64.b64encode(encrypted).decode()
    
    def _decrypt_data(self, encrypted_data: str) -> str:
        """
        Decrypt string data.
        
        Args:
            encrypted_data: Base64 encoded encrypted data
            
        Returns:
            Decrypted string data
        """
        if not self.encryption_enabled:
            return encrypted_data
        
        try:
            encrypted_bytes = base64.b64decode(encrypted_data.encode())
            decrypted = self.cipher.decrypt(encrypted_bytes)
            return decrypted.decode()
        except Exception as e:
            # If decryption fails, assume data is not encrypted
            return encrypted_data
    
    def _encrypt_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Encrypt sensitive metadata fields.
        
        Args:
            metadata: Metadata dictionary
            
        Returns:
            Metadata with encrypted sensitive fields
        """
        if not self.encryption_enabled:
            return metadata
        
        encrypted_metadata = metadata.copy()
        
        # Encrypt sensitive fields
        sensitive_fields = ['file_path', 'name']
        for field in sensitive_fields:
            if field in encrypted_metadata:
                encrypted_metadata[field] = self._encrypt_data(str(encrypted_metadata[field]))
        
        return encrypted_metadata
    
    def _decrypt_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Decrypt sensitive metadata fields.
        
        Args:
            metadata: Metadata dictionary with encrypted fields
            
        Returns:
            Metadata with decrypted sensitive fields
        """
        if not self.encryption_enabled:
            return metadata
        
        decrypted_metadata = metadata.copy()
        
        # Decrypt sensitive fields
        sensitive_fields = ['file_path', 'name']
        for field in sensitive_fields:
            if field in decrypted_metadata:
                decrypted_metadata[field] = self._decrypt_data(str(decrypted_metadata[field]))
        
        return decrypted_metadata
    
    def store_chunks(self, chunks: List[CodeChunk]) -> bool:
        """
        Store code chunks with embeddings and metadata in the vector database.
        
        Args:
            chunks: List of CodeChunk objects with embeddings and metadata
            
        Returns:
            True if storage successful, False otherwise
            
        Raises:
            DatabaseConnectionError: If database operation fails
            ValueError: If chunks are invalid or missing embeddings
        """
        if not chunks:
            return True  # Nothing to store
        
        # Validate all chunks have embeddings
        for chunk in chunks:
            if chunk.embedding is None:
                raise ValueError(f"Chunk {chunk.chunk_id} missing embedding")
            if not isinstance(chunk.embedding, list) or not chunk.embedding:
                raise ValueError(f"Chunk {chunk.chunk_id} has invalid embedding")
        
        try:
            # Prepare data for ChromaDB
            ids = [chunk.chunk_id for chunk in chunks]
            embeddings = [chunk.embedding for chunk in chunks]
            
            # Encrypt content if encryption is enabled
            if self.encryption_enabled:
                documents = [self._encrypt_data(chunk.content) for chunk in chunks]
                metadatas = [self._encrypt_metadata(chunk.metadata) for chunk in chunks]
            else:
                documents = [chunk.content for chunk in chunks]
                metadatas = [chunk.metadata for chunk in chunks]
            
            # Store in ChromaDB collection
            self.collection.add(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas
            )
            
            return True
            
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to store chunks: {e}")
    
    def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[CodeChunk]:
        """
        Search for similar code chunks using query embedding.
        
        Args:
            query_embedding: Vector representation of the query
            k: Number of results to return (default: 5)
            filter_metadata: Optional metadata filters (e.g., {"file_path": "auth.py"})
                           For multiple filters, they will be combined with AND logic
            
        Returns:
            List of top k most similar CodeChunk objects, ordered by similarity
            
        Raises:
            DatabaseConnectionError: If database operation fails
            ValueError: If query_embedding is invalid
        """
        if not query_embedding or not isinstance(query_embedding, list):
            raise ValueError("query_embedding must be a non-empty list of floats")
        
        if k <= 0:
            raise ValueError("k must be positive")
        
        # Convert simple dict filters to ChromaDB format for multiple conditions
        where_clause = None
        if filter_metadata:
            # Encrypt filter values if encryption is enabled
            if self.encryption_enabled:
                encrypted_filters = {}
                for key, value in filter_metadata.items():
                    if key in ['file_path', 'name']:
                        encrypted_filters[key] = self._encrypt_data(str(value))
                    else:
                        encrypted_filters[key] = value
                filter_metadata = encrypted_filters
            
            if len(filter_metadata) == 1:
                # Single filter - use as is
                where_clause = filter_metadata
            else:
                # Multiple filters - wrap in $and operator
                where_clause = {"$and": [{key: value} for key, value in filter_metadata.items()]}
        
        try:
            # Perform similarity search in ChromaDB
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                where=where_clause,
                include=["documents", "metadatas", "embeddings", "distances"]
            )
            
            # Convert results back to CodeChunk objects
            chunks = []
            if results["ids"] and results["ids"][0]:  # Check if we have results
                for i in range(len(results["ids"][0])):
                    # Convert numpy array to list if needed
                    embedding = results["embeddings"][0][i] if results["embeddings"] else None
                    if embedding is not None and hasattr(embedding, 'tolist'):
                        embedding = embedding.tolist()
                    
                    # Decrypt content and metadata if encryption is enabled
                    content = results["documents"][0][i]
                    metadata = results["metadatas"][0][i]
                    
                    if self.encryption_enabled:
                        content = self._decrypt_data(content)
                        metadata = self._decrypt_metadata(metadata)
                    
                    chunk = CodeChunk(
                        content=content,
                        metadata=metadata,
                        chunk_id=results["ids"][0][i],
                        embedding=embedding
                    )
                    chunks.append(chunk)
            
            return chunks
            
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to perform similarity search: {e}")
    
    def delete_by_file(self, file_path: str) -> bool:
        """
        Delete all chunks associated with a specific file path.
        
        This method is used for incremental updates when a file is re-ingested.
        
        Args:
            file_path: Path to the file whose chunks should be deleted
            
        Returns:
            True if deletion successful, False otherwise
            
        Raises:
            DatabaseConnectionError: If database operation fails
        """
        if not file_path or not file_path.strip():
            raise ValueError("file_path must be a non-empty string")
        
        try:
            # Query for chunks with matching file_path
            results = self.collection.get(
                where={"file_path": file_path},
                include=["documents"]
            )
            
            # Delete the chunks if any exist
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
            
            return True
            
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to delete chunks for file {file_path}: {e}")
    
    def get_collection_info(self) -> Dict[str, Any]:
        """
        Get information about the vector database collection.
        
        Returns:
            Dictionary with collection statistics and metadata
        """
        try:
            count = self.collection.count()
            return {
                "collection_name": self.collection.name,
                "total_chunks": count,
                "persist_directory": str(self.persist_directory),
                "encryption_enabled": self.encryption_enabled,
                "encryption_available": ENCRYPTION_AVAILABLE
            }
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to get collection info: {e}")
    
    @staticmethod
    def generate_encryption_key() -> str:
        """
        Generate a new encryption key for use with the vector database.
        
        Returns:
            Base64 encoded encryption key
            
        Raises:
            ValueError: If encryption is not available
        """
        if not ENCRYPTION_AVAILABLE:
            raise ValueError(
                "Encryption support not available. Install cryptography: pip install cryptography"
            )
        
        key = Fernet.generate_key()
        return key.decode()
    
    def reset_database(self) -> bool:
        """
        Reset the entire database (delete all data).
        
        WARNING: This will permanently delete all stored chunks and embeddings.
        
        Returns:
            True if reset successful
            
        Raises:
            DatabaseConnectionError: If database operation fails
        """
        try:
            # Delete the collection
            self.client.delete_collection(name="code_chunks")
            
            # Recreate the collection
            self.collection = self.client.get_or_create_collection(
                name="code_chunks",
                metadata={"description": "Code chunks with embeddings and metadata"}
            )
            
            return True
            
        except Exception as e:
            raise DatabaseConnectionError(f"Failed to reset database: {e}")
    
    def _verify_no_external_connections_required(self) -> None:
        """
        Verify that no external connections or cloud services are required.
        
        This method checks that the vector database operates entirely locally
        without requiring any external API keys or cloud service connections,
        satisfying Requirements 5.7, 17.6, and 18.2.
        
        Raises:
            RuntimeError: If external service dependencies are detected
        """
        import os
        
        # List of environment variables that would indicate cloud vector database usage
        cloud_db_keys = [
            'PINECONE_API_KEY',
            'WEAVIATE_API_KEY', 
            'QDRANT_API_KEY',
            'MILVUS_API_KEY',
            'CHROMA_SERVER_HOST',  # Indicates remote ChromaDB server
            'CHROMA_SERVER_HTTP_PORT',
            'ELASTICSEARCH_URL',
            'OPENSEARCH_URL'
        ]
        
        detected_keys = []
        for key in cloud_db_keys:
            if key in os.environ and os.environ[key].strip():
                detected_keys.append(key)
        
        if detected_keys:
            raise RuntimeError(
                f"Detected environment variables for cloud vector databases: {detected_keys}. "
                f"This violates the zero-cost requirement (5.7, 17.6, 18.2). "
                f"The system must use only local ChromaDB without external connections."
            )
    
    def _assert_no_network_requests_during_operations(self) -> None:
        """
        Assert that no network requests are made during database operations.
        
        This method provides a runtime check to ensure zero-cost operation
        by verifying that database operations don't attempt to make external
        network calls, satisfying Requirements 17.6 and 18.2.
        
        Note: This is a lightweight check. More comprehensive network isolation
        testing is performed in the test suite.
        """
        # This is a documentation/assertion method that serves as a contract
        # The actual network isolation is enforced by using ChromaDB in local mode
        # with PersistentClient which stores data locally on disk
        
        # Verify we're using PersistentClient (local) not HttpClient (remote)
        if hasattr(self.client, '_api') and hasattr(self.client._api, '_host'):
            # If _host exists, we might be using HttpClient (remote)
            raise RuntimeError(
                "ChromaDB client appears to be configured for remote access. "
                "This violates zero-cost requirements (17.6, 18.2). "
                "Must use PersistentClient for local-only operation."
            )
    
    def verify_zero_cost_operation(self) -> bool:
        """
        Verify that the vector database meets zero-cost operation requirements.
        
        This method can be called to explicitly verify that:
        - No cloud services or external connections are required (Requirement 5.7)
        - The system operates without network requests (Requirements 17.6, 18.2)
        
        Returns:
            True if zero-cost requirements are met
            
        Raises:
            RuntimeError: If zero-cost requirements are violated
        """
        # Check for cloud database environment variables
        self._verify_no_external_connections_required()
        
        # Verify local-only database configuration
        self._assert_no_network_requests_during_operations()
        
        # Verify ChromaDB client is properly initialized for local operation
        if not hasattr(self, 'client') or self.client is None:
            raise RuntimeError("ChromaDB client not properly initialized for local operation")
        
        # Verify collection is available (indicates successful local initialization)
        if not hasattr(self, 'collection') or self.collection is None:
            raise RuntimeError("ChromaDB collection not available - local database may not be properly initialized")
        
        # Verify persist directory exists and is writable
        if not self.persist_directory.exists():
            raise RuntimeError(f"Persist directory {self.persist_directory} does not exist")
        
        if not os.access(self.persist_directory, os.W_OK):
            raise RuntimeError(f"Persist directory {self.persist_directory} is not writable")
        
        return True
    def _verify_no_external_connections_required(self) -> None:
        """
        Verify that no external connections or cloud services are required.

        This method checks that the vector database operates entirely locally
        without requiring any external API keys or cloud service connections,
        satisfying Requirements 5.7, 17.6, and 18.2.

        Raises:
            RuntimeError: If external service dependencies are detected
        """
        import os

        # List of environment variables that would indicate cloud vector database usage
        cloud_db_keys = [
            'PINECONE_API_KEY',
            'WEAVIATE_API_KEY',
            'QDRANT_API_KEY',
            'MILVUS_API_KEY',
            'CHROMA_SERVER_HOST',  # Indicates remote ChromaDB server
            'CHROMA_SERVER_HTTP_PORT',
            'ELASTICSEARCH_URL',
            'OPENSEARCH_URL'
        ]

        detected_keys = []
        for key in cloud_db_keys:
            if key in os.environ and os.environ[key].strip():
                detected_keys.append(key)

        if detected_keys:
            raise RuntimeError(
                f"Detected environment variables for cloud vector databases: {detected_keys}. "
                f"This violates the zero-cost requirement (5.7, 17.6, 18.2). "
                f"The system must use only local ChromaDB without external connections."
            )

    def _assert_no_network_requests_during_operations(self) -> None:
        """
        Assert that no network requests are made during database operations.

        This method provides a runtime check to ensure zero-cost operation
        by verifying that database operations don't attempt to make external
        network calls, satisfying Requirements 17.6 and 18.2.

        Note: This is a lightweight check. More comprehensive network isolation
        testing is performed in the test suite.
        """
        # This is a documentation/assertion method that serves as a contract
        # The actual network isolation is enforced by using ChromaDB in local mode
        # with PersistentClient which stores data locally on disk

        # Verify we're using PersistentClient (local) not HttpClient (remote)
        if hasattr(self.client, '_api') and hasattr(self.client._api, '_host'):
            # If _host exists, we might be using HttpClient (remote)
            raise RuntimeError(
                "ChromaDB client appears to be configured for remote access. "
                "This violates zero-cost requirements (17.6, 18.2). "
                "Must use PersistentClient for local-only operation."
            )

    def verify_zero_cost_operation(self) -> bool:
        """
        Verify that the vector database meets zero-cost operation requirements.

        This method can be called to explicitly verify that:
        - No cloud services or external connections are required (Requirement 5.7)
        - The system operates without network requests (Requirements 17.6, 18.2)

        Returns:
            True if zero-cost requirements are met

        Raises:
            RuntimeError: If zero-cost requirements are violated
        """
        # Check for cloud database environment variables
        self._verify_no_external_connections_required()

        # Verify local-only database configuration
        self._assert_no_network_requests_during_operations()

        # Verify ChromaDB client is properly initialized for local operation
        if not hasattr(self, 'client') or self.client is None:
            raise RuntimeError("ChromaDB client not properly initialized for local operation")

        # Verify collection is available (indicates successful local initialization)
        if not hasattr(self, 'collection') or self.collection is None:
            raise RuntimeError("ChromaDB collection not available - local database may not be properly initialized")

        # Verify persist directory exists and is writable
        if not self.persist_directory.exists():
            raise RuntimeError(f"Persist directory {self.persist_directory} does not exist")

        if not os.access(self.persist_directory, os.W_OK):
            raise RuntimeError(f"Persist directory {self.persist_directory} is not writable")

        return True

    def _verify_no_external_connections_required(self) -> None:
        """
        Verify that no external connections or cloud services are required.

        This method checks that the vector database operates entirely locally
        without requiring any external API keys or cloud service connections,
        satisfying Requirements 5.7, 17.6, and 18.2.

        Raises:
            RuntimeError: If external service dependencies are detected
        """
        import os

        # List of environment variables that would indicate cloud vector database usage
        cloud_db_keys = [
            'PINECONE_API_KEY',
            'WEAVIATE_API_KEY',
            'QDRANT_API_KEY',
            'MILVUS_API_KEY',
            'CHROMA_SERVER_HOST',  # Indicates remote ChromaDB server
            'CHROMA_SERVER_HTTP_PORT',
            'ELASTICSEARCH_URL',
            'OPENSEARCH_URL'
        ]

        detected_keys = []
        for key in cloud_db_keys:
            if key in os.environ and os.environ[key].strip():
                detected_keys.append(key)

        if detected_keys:
            raise RuntimeError(
                f"Detected environment variables for cloud vector databases: {detected_keys}. "
                f"This violates the zero-cost requirement (5.7, 17.6, 18.2). "
                f"The system must use only local ChromaDB without external connections."
            )

    def _assert_no_network_requests_during_operations(self) -> None:
        """
        Assert that no network requests are made during database operations.

        This method provides a runtime check to ensure zero-cost operation
        by verifying that database operations don't attempt to make external
        network calls, satisfying Requirements 17.6 and 18.2.

        Note: This is a lightweight check. More comprehensive network isolation
        testing is performed in the test suite.
        """
        # This is a documentation/assertion method that serves as a contract
        # The actual network isolation is enforced by using ChromaDB in local mode
        # with PersistentClient which stores data locally on disk

        # Verify we're using PersistentClient (local) not HttpClient (remote)
        if hasattr(self.client, '_api') and hasattr(self.client._api, '_host'):
            # If _host exists, we might be using HttpClient (remote)
            raise RuntimeError(
                "ChromaDB client appears to be configured for remote access. "
                "This violates zero-cost requirements (17.6, 18.2). "
                "Must use PersistentClient for local-only operation."
            )

    def verify_zero_cost_operation(self) -> bool:
        """
        Verify that the vector database meets zero-cost operation requirements.

        This method can be called to explicitly verify that:
        - No cloud services or external connections are required (Requirement 5.7)
        - The system operates without network requests (Requirements 17.6, 18.2)

        Returns:
            True if zero-cost requirements are met

        Raises:
            RuntimeError: If zero-cost requirements are violated
        """
        # Check for cloud database environment variables
        self._verify_no_external_connections_required()

        # Verify local-only database configuration
        self._assert_no_network_requests_during_operations()

        # Verify ChromaDB client is properly initialized for local operation
        if not hasattr(self, 'client') or self.client is None:
            raise RuntimeError("ChromaDB client not properly initialized for local operation")

        # Verify collection is available (indicates successful local initialization)
        if not hasattr(self, 'collection') or self.collection is None:
            raise RuntimeError("ChromaDB collection not available - local database may not be properly initialized")

        # Verify persist directory exists and is writable
        if not self.persist_directory.exists():
            raise RuntimeError(f"Persist directory {self.persist_directory} does not exist")

        if not os.access(self.persist_directory, os.W_OK):
            raise RuntimeError(f"Persist directory {self.persist_directory} is not writable")

        return True
