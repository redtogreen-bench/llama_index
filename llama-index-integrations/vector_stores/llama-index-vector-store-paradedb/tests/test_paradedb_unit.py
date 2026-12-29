"""Unit tests for ParadeDBVectorStore that do not require a running database."""

from typing import Any, Dict, List
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from sqlalchemy.orm import declarative_base

from llama_index.vector_stores.paradedb.base import (
    ParadeDBVectorStore,
    get_bm25_data_model,
)
from llama_index.vector_stores.postgres.base import DBEmbeddingRow, PGVectorStore

PARAMS: Dict[str, Any] = {
    "host": "localhost",
    "user": "postgres",
    "password": "password",
    "port": 5432,
    "database": "test_db",
}


def _make_store(**kwargs: Any) -> ParadeDBVectorStore:
    params = {**PARAMS, **kwargs}
    return ParadeDBVectorStore.from_params(**params)


class _FakeRow:
    def __init__(self, node_id: str, text: str, metadata: Dict[str, Any], rank: float):
        self.id = 1
        self.node_id = node_id
        self.text = text
        self.metadata_ = metadata
        self.rank = rank

    def _asdict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "node_id": self.node_id,
            "text": self.text,
            "metadata_": self.metadata_,
            "rank": self.rank,
        }


class _FakeSession:
    def __init__(self, rows: List[_FakeRow]) -> None:
        self.rows = rows
        self.executed: List[Any] = []
        self.committed = False
        self.rolled_back = False

    def __enter__(self) -> "_FakeSession":
        return self

    def __exit__(self, *args: object) -> bool:
        return False

    def begin(self) -> "_FakeSession":
        return self

    def execute(self, statement: Any) -> Any:
        self.executed.append(statement)
        result = MagicMock()
        result.all.return_value = self.rows
        return result

    def commit(self) -> None:
        self.committed = True

    def rollback(self) -> None:
        self.rolled_back = True


class _FakeAsyncSession(_FakeSession):
    async def __aenter__(self) -> "_FakeAsyncSession":
        return self

    async def __aexit__(self, *args: object) -> bool:
        return False

    def begin(self) -> "_FakeAsyncSession":
        return self

    async def execute(self, statement: Any) -> Any:
        self.executed.append(statement)
        result = MagicMock()
        result.all.return_value = self.rows
        return result


def test_get_bm25_data_model_defaults() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "documents",
        "paradedb",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=False,
        embed_dim=4,
    )

    assert model.__tablename__ == "data_documents"
    assert model.__name__ == "Datadocuments"
    assert model.__table__.schema == "paradedb"
    assert "embedding" in model.__table__.columns


def test_get_bm25_data_model_options() -> None:
    model = get_bm25_data_model(
        declarative_base(),
        "documents",
        "custom",
        hybrid_search=True,
        text_search_config="english",
        cache_okay=True,
        embed_dim=8,
        use_jsonb=True,
        use_halfvec=True,
        indexed_metadata_keys={("category", "text"), ("count", "int")},
    )

    assert model.__tablename__ == "data_documents"
    assert model.__table__.schema == "custom"
    index_names = {index.name for index in model.__table__.indexes}
    assert "documents_idx_category_text" in index_names
    assert "documents_idx_count_int" in index_names


def test_get_bm25_data_model_invalid_metadata_type() -> None:
    with pytest.raises(ValueError, match="Invalid type"):
        get_bm25_data_model(
            declarative_base(),
            "documents",
            "paradedb",
            hybrid_search=True,
            text_search_config="english",
            cache_okay=False,
            indexed_metadata_keys={("category", "not-a-type")},
        )


def test_from_params_builds_connection_strings() -> None:
    store = _make_store(table_name="documents", schema_name="custom", embed_dim=4)

    assert store.class_name() == "ParadeDBVectorStore"
    assert store.connection_string == (
        "postgresql+psycopg2://postgres:password@localhost:5432/test_db"
    )
    assert store.async_connection_string == (
        "postgresql+asyncpg://postgres:password@localhost:5432/test_db"
    )
    assert store.table_name == "documents"
    assert store.schema_name == "custom"
    assert store.embed_dim == 4
    assert store.use_bm25 is True
    assert store._table_class.__tablename__ == "data_documents"


def test_from_params_uses_explicit_connection_strings() -> None:
    store = ParadeDBVectorStore.from_params(
        connection_string="postgresql+psycopg2://explicit/db",
        async_connection_string="postgresql+asyncpg://explicit/db",
        table_name="documents",
        use_bm25=False,
    )

    assert store.connection_string == "postgresql+psycopg2://explicit/db"
    assert store.async_connection_string == "postgresql+asyncpg://explicit/db"
    assert store.use_bm25 is False


def test_from_params_without_bm25_keeps_parent_table_model() -> None:
    store = _make_store(table_name="documents", use_bm25=False, hybrid_search=True)

    assert store.use_bm25 is False
    assert store._table_class.__tablename__ == "data_documents"
    assert hasattr(store._table_class, "text_search_tsv")


def test_create_extension_creates_pg_search() -> None:
    store = _make_store(table_name="documents")
    session = _FakeSession([])
    store._session = lambda: session

    with patch.object(PGVectorStore, "_create_extension") as parent_create:
        store._create_extension()

    parent_create.assert_called_once_with()
    assert session.committed is True
    assert len(session.executed) == 1
    assert "pg_search" in str(session.executed[0])


def test_create_extension_skips_pg_search_when_bm25_disabled() -> None:
    store = _make_store(table_name="documents", use_bm25=False)
    session = _FakeSession([])
    store._session = lambda: session

    with patch.object(PGVectorStore, "_create_extension") as parent_create:
        store._create_extension()

    parent_create.assert_called_once_with()
    assert session.executed == []


def test_create_extension_logs_pg_search_failure() -> None:
    store = _make_store(table_name="documents")
    session = _FakeSession([])
    session.execute = MagicMock(side_effect=RuntimeError("no pg_search"))
    store._session = lambda: session

    with patch.object(PGVectorStore, "_create_extension"):
        store._create_extension()

    assert session.execute.called


def test_create_bm25_index_executes_statement() -> None:
    store = _make_store(table_name="documents")
    session = _FakeSession([])
    store._session = lambda: session

    store._create_bm25_index()

    assert session.committed is True
    assert len(session.executed) == 1
    statement = str(session.executed[0])
    assert "USING bm25" in statement
    assert "data_documents_bm25_idx" in statement


def test_create_bm25_index_rolls_back_and_raises() -> None:
    store = _make_store(table_name="documents")
    session = _FakeSession([])
    session.execute = MagicMock(side_effect=RuntimeError("index failed"))
    store._session = lambda: session

    with pytest.raises(RuntimeError, match="index failed"):
        store._create_bm25_index()

    assert session.rolled_back is True


def test_initialize_creates_bm25_index() -> None:
    store = _make_store(table_name="documents")
    store._create_bm25_index = MagicMock()

    with patch.object(PGVectorStore, "_initialize") as parent_initialize:
        store._initialize()

    parent_initialize.assert_called_once_with()
    store._create_bm25_index.assert_called_once_with()


def test_initialize_skips_bm25_index_when_disabled() -> None:
    store = _make_store(table_name="documents", use_bm25=False)
    store._create_bm25_index = MagicMock()

    with patch.object(PGVectorStore, "_initialize"):
        store._initialize()

    store._create_bm25_index.assert_not_called()


def test_initialize_skips_bm25_index_when_setup_disabled() -> None:
    store = _make_store(table_name="documents", perform_setup=False)
    store._create_bm25_index = MagicMock()

    with patch.object(PGVectorStore, "_initialize"):
        store._initialize()

    store._create_bm25_index.assert_not_called()


def test_initialize_swallows_bm25_index_error_by_default() -> None:
    store = _make_store(table_name="documents")
    store._create_bm25_index = MagicMock(side_effect=RuntimeError("index failed"))

    with patch.object(PGVectorStore, "_initialize"):
        store._initialize()

    store._create_bm25_index.assert_called_once_with()


def test_initialize_raises_bm25_index_error_when_configured() -> None:
    store = ParadeDBVectorStore(
        connection_string="postgresql+psycopg2://localhost/test_db",
        async_connection_string="postgresql+asyncpg://localhost/test_db",
        table_name="documents",
        schema_name="paradedb",
        use_bm25=True,
        initialization_fail_on_error=True,
    )
    store._create_bm25_index = MagicMock(side_effect=RuntimeError("index failed"))

    with patch.object(PGVectorStore, "_initialize"):
        with pytest.raises(RuntimeError, match="index failed"):
            store._initialize()


def test_build_sparse_query_uses_parent_when_bm25_disabled() -> None:
    store = _make_store(table_name="documents", use_bm25=False)

    with patch.object(
        PGVectorStore, "_build_sparse_query", return_value="parent-query"
    ) as parent_query:
        result = store._build_sparse_query("fox", 5)

    assert result == "parent-query"
    parent_query.assert_called_once_with("fox", 5, None)


def test_build_sparse_query_requires_query_string() -> None:
    store = _make_store(table_name="documents")

    with pytest.raises(ValueError, match="query_str must be specified"):
        store._build_sparse_query(None, 5)


def test_build_sparse_query_cleans_special_characters() -> None:
    store = _make_store(table_name="documents")

    statement = store._build_sparse_query("who' &..s | (the): <-> **fox**?!!!", 3)

    compiled = statement.compile()
    cleaned_query = compiled.params["query"]
    assert "who" in cleaned_query
    assert "fox" in cleaned_query
    assert "'" not in cleaned_query
    assert "&" not in cleaned_query
    assert "*" not in cleaned_query
    assert compiled.params["limit"] == 3
    assert "paradedb.score(id)" in str(statement)


def test_build_sparse_query_warns_about_metadata_filters() -> None:
    store = _make_store(table_name="documents")

    with patch("llama_index.vector_stores.paradedb.base._logger") as logger:
        store._build_sparse_query("fox", 3, metadata_filters=MagicMock())

    logger.warning.assert_called_once()


def test_sparse_query_with_rank_uses_parent_when_bm25_disabled() -> None:
    store = _make_store(table_name="documents", use_bm25=False)

    with patch.object(
        PGVectorStore, "_sparse_query_with_rank", return_value=[]
    ) as parent_query:
        result = store._sparse_query_with_rank("fox", 5)

    assert result == []
    parent_query.assert_called_once_with("fox", 5, None)


def test_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store(table_name="documents")
    row = _FakeRow("node-1", "lorem ipsum", {"key": "value"}, 0.75)
    session = _FakeSession([row])
    store._session = lambda: session

    result = store._sparse_query_with_rank("fox", 5)

    assert result == [
        DBEmbeddingRow(
            node_id="node-1",
            text="lorem ipsum",
            metadata={"key": "value"},
            custom_fields={},
            similarity=0.75,
        )
    ]
    assert len(session.executed) == 1


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_uses_parent_when_bm25_disabled() -> None:
    store = _make_store(table_name="documents", use_bm25=False)

    with patch.object(
        PGVectorStore,
        "_async_sparse_query_with_rank",
        new=AsyncMock(return_value=[]),
    ) as parent_query:
        result = await store._async_sparse_query_with_rank("fox", 5)

    assert result == []
    parent_query.assert_awaited_once_with("fox", 5, None)


@pytest.mark.asyncio
async def test_async_sparse_query_with_rank_maps_rows() -> None:
    store = _make_store(table_name="documents")
    row = _FakeRow("node-1", "lorem ipsum", {"key": "value"}, 0.75)
    session = _FakeAsyncSession([row])
    store._async_session = lambda: session

    result = await store._async_sparse_query_with_rank("fox", 5)

    assert result == [
        DBEmbeddingRow(
            node_id="node-1",
            text="lorem ipsum",
            metadata={"key": "value"},
            custom_fields={},
            similarity=0.75,
        )
    ]
    assert len(session.executed) == 1
