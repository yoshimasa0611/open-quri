"""index.sqlite に対するローカル検索（Retriever 実装）

matsuolab/quri の検索ツールの挙動仕様を sqlite で再現する:

- keyword 検索: `PostgresKeywordSearchTool` の ILIKE 検索を LIKE で再現。
  トークン OR マッチ + ヒット数降順、score は 1.0 固定。
- vector 検索: `S3VectorsMaterialSearchTool` を総当たりコサイン類似度で再現。
  チャンク一致をブロック全文に展開する（Small-to-Big）。
- visible フィルタは検索層では行わない（出典表示の境界はエンジン側。
  matsuolab/quri の infra/CLAUDE.md "Chat RAG: visible Semantics" 参照）。
- scope ヒット 0 件でも scope なしで再検索しない（認可境界を越えた漏洩を防ぐポリシー）。
"""

import asyncio
import logging
import shlex
import sqlite3
from array import array
from typing import Any
from uuid import UUID

from quri_chat_core.domain.retrieval import RetrievedBlock

from src.infrastructure.embeddings import Embedder

logger = logging.getLogger(__name__)

_MAX_WORDS = 8


def _tokenize(query: str) -> list[str]:
    """クエリ文字列をトークンに分解する（matsuolab/quri の keyword_search_tool と同一）。

    ダブルクォートで囲まれた部分はフレーズとして保持する。
    不正なクォートの場合は素朴な空白分割にフォールバックする。
    """
    lex = shlex.shlex(query, posix=True)
    lex.quotes = '"'
    lex.escape = ""
    lex.whitespace_split = True
    try:
        raw = list(lex)
    except ValueError:
        raw = query.split()
    return list(dict.fromkeys(t for t in raw if t))[:_MAX_WORDS]


def _escape_like(token: str) -> str:
    """LIKE 検索用に特殊文字をエスケープする（ESCAPE '\\' と組み合わせて使用）"""
    token = token.replace("\\", "\\\\")
    token = token.replace("%", "\\%")
    token = token.replace("_", "\\_")
    return token


def _embedding_to_blob(embedding: list[float]) -> bytes:
    """埋め込みベクトルを float32 リトルエンディアン BLOB に変換する"""
    return array("f", embedding).tobytes()


def _blob_to_embedding(blob: bytes) -> array:
    """BLOB を float32 配列に復元する"""
    a = array("f")
    a.frombytes(blob)
    return a


def _cosine_similarity(query: list[float], target: array) -> float:
    """コサイン類似度。OpenAI 埋め込みは単位ベクトルだが、次元数を減らした Gemini 埋め込みや
    フェイク埋め込みは単位ベクトルではないため、正規化込みで計算する。"""
    dot = 0.0
    q_norm = 0.0
    t_norm = 0.0
    for q, t in zip(query, target, strict=True):
        dot += q * t
        q_norm += q * q
        t_norm += t * t
    if q_norm == 0.0 or t_norm == 0.0:
        return 0.0
    return dot / ((q_norm**0.5) * (t_norm**0.5))


_BLOCK_COLUMNS = """
    b.id            AS block_id,
    b.content       AS content,
    b.page_number   AS page_number,
    m.id            AS material_id,
    m.title         AS title,
    m.visible       AS visible,
    m.file_name     AS file_name,
    m.course_slug   AS course_slug,
    m.lecture_slug  AS lecture_slug
"""


def _row_to_block(
    row: sqlite3.Row, *, retrieval_source: str, score: float, content: str | None = None
) -> RetrievedBlock:
    return RetrievedBlock(
        block_id=UUID(row["block_id"]),
        content=content if content is not None else row["content"],
        retrieval_source=retrieval_source,  # type: ignore[arg-type]
        title=row["title"],
        material_id=UUID(row["material_id"]),
        visible=bool(row["visible"]),
        source_uri=row["file_name"],
        score=score,
        page_number=row["page_number"],
        course_slug=row["course_slug"],
        lecture_slug=row["lecture_slug"],
    )


class SqliteKeywordRetriever:
    """LIKE による教材キーワード検索（matsuolab/quri の PostgresKeywordSearchTool 互換）"""

    def __init__(self, conn: sqlite3.Connection, *, top_k: int = 5):
        self._conn = conn
        self._top_k = top_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        return await asyncio.to_thread(self._search_sync, query, course_slug, lecture_slug)

    def _search_sync(
        self,
        query: str,
        course_slug: str | None,
        lecture_slug: str | None,
    ) -> list[RetrievedBlock]:
        words = _tokenize(query)
        if not words:
            logger.info("キーワード検索完了: query=%r, 件数=%d", query, 0)
            return []

        params: list[Any] = []
        like_clauses: list[str] = []
        for word in words:
            like_clauses.append("b.content LIKE ? ESCAPE '\\'")
            params.append(f"%{_escape_like(word)}%")

        where_like = (
            like_clauses[0] if len(like_clauses) == 1 else "(" + " OR ".join(like_clauses) + ")"
        )
        hit_count_expr = " + ".join(
            f"CASE WHEN {clause} THEN 1 ELSE 0 END" for clause in like_clauses
        )
        # hit_count_expr 内のプレースホルダにも同じ値を渡す
        params = params + params

        sql = f"""
            SELECT {_BLOCK_COLUMNS}, ({hit_count_expr}) AS hit_count
            FROM blocks b
            INNER JOIN materials m ON m.id = b.material_id
            WHERE {where_like}
        """

        if course_slug:
            sql += " AND m.course_slug = ?"
            params.append(course_slug)
        if lecture_slug:
            sql += " AND m.lecture_slug = ?"
            params.append(lecture_slug)

        # 質問に講義回が指定されていれば、その講義回の教材を優先する
        lecture_word = next(
            (w for w in words
             if w.startswith("第") and w.endswith("回") and w[1:-1].isdigit()),
            None,
        )
        if lecture_word:
            sql += " ORDER BY (m.title LIKE ?) DESC, hit_count DESC, b.rowid DESC LIMIT ?"
            params.append(f"%{lecture_word}%")
        else:
            sql += " ORDER BY hit_count DESC, b.rowid DESC LIMIT ?"
        params.append(self._top_k)

        rows = self._conn.execute(sql, params).fetchall()
        results = [_row_to_block(row, retrieval_source="keyword", score=1.0) for row in rows]
        logger.info("キーワード検索完了: query=%r, 件数=%d", query, len(results))
        return results


class SqliteVectorRetriever:
    """総当たりコサイン類似度による教材ベクトル検索

    （matsuolab/quri の S3VectorsMaterialSearchTool 互換、Small-to-Big 込み）
    """

    def __init__(self, conn: sqlite3.Connection, embedder: Embedder, *, top_k: int = 5):
        self._conn = conn
        self._embedder = embedder
        self._top_k = top_k

    async def search(
        self,
        query: str,
        course_slug: str | None = None,
        lecture_slug: str | None = None,
    ) -> list[RetrievedBlock]:
        logger.info(
            "RAG 検索開始: query=%r, course=%s, lecture=%s, top_k=%d",
            query,
            course_slug,
            lecture_slug,
            self._top_k,
        )
        embedding = await self._embedder.embed(query)
        results = await asyncio.to_thread(self._search_sync, embedding, course_slug, lecture_slug)
        logger.info("RAG 検索完了: returned=%d", len(results))
        return results

    def _search_sync(
        self,
        embedding: list[float],
        course_slug: str | None,
        lecture_slug: str | None,
    ) -> list[RetrievedBlock]:
        params: list[Any] = []
        sql = f"""
            SELECT {_BLOCK_COLUMNS}, c.chunk_text AS chunk_text, c.embedding AS embedding
            FROM chunks c
            INNER JOIN blocks b ON b.id = c.block_id
            INNER JOIN materials m ON m.id = b.material_id
            WHERE 1 = 1
        """
        # scope ヒット 0 件で scope-less に再検索すると認可境界を越えた漏洩を起こすため、
        # ここでは fallback せず空結果のままにする。
        if course_slug:
            sql += " AND m.course_slug = ?"
            params.append(course_slug)
        if lecture_slug:
            sql += " AND m.lecture_slug = ?"
            params.append(lecture_slug)

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in self._conn.execute(sql, params):
            score = _cosine_similarity(embedding, _blob_to_embedding(row["embedding"]))
            scored.append((score, row))

        scored.sort(key=lambda pair: pair[0], reverse=True)

        # Small-to-Big: チャンク一致をブロック全文（blocks.content）に展開して返す
        return [
            _row_to_block(row, retrieval_source="vector", score=score)
            for score, row in scored[: self._top_k]
        ]
