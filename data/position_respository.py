import json
import logging
import asyncpg
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Union, Dict, Any
from dataclasses import asdict
import asyncio

import numpy as np

from data.models import TradePosition, TradeDirection, ExitReason
from config.settings import (
    DB_CONNECTION_STR
)

class TradePositionRepositoryError(Exception):
    """Base exception for TradePositionRepository errors."""
    pass


class DatabaseConnectionError(TradePositionRepositoryError):
    """Raised when database connection fails."""
    pass


class PositionNotFoundError(TradePositionRepositoryError):
    """Raised when a position is not found."""
    pass


class InvalidPositionDataError(TradePositionRepositoryError):
    """Raised when position data is invalid."""
    pass


class TradePositionRepository:
    """
    Repository for managing trade positions in PostgreSQL database.

    This class provides async database operations for trade positions
    with proper error handling, logging, and data validation.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the repository with PostgreSQL connection string and optional logger.

        Args:
            connection_string: PostgreSQL connection string (e.g., "postgresql://user:pass@host:port/dbname")
            logger: Optional logger instance. If None, creates a default logger.

        Raises:
            DatabaseConnectionError: If database setup fails
        """
        self.connection_string = "postgresql://postgres:admin@localhost:5432/market"#_CONNECTION_STR
        self.logger = logger or self._setup_default_logger()
        self._pool = None

    def _setup_default_logger(self) -> logging.Logger:
        """Set up default logger if none provided."""
        logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            logger.setLevel(logging.INFO)
        return logger

    async def initialize(self):
        """Initialize the connection pool and setup database."""
        try:
            self._pool = await asyncpg.create_pool(
                self.connection_string,
                min_size=5,
                max_size=20,
                command_timeout=30
            )
            await self._setup_database()
            self.logger.info("TradePositionRepository initialized with PostgreSQL")
        except Exception as e:
            self.logger.error(f"Failed to initialize repository: {e}")
            raise DatabaseConnectionError(f"Database initialization failed: {e}") from e

    async def close(self):
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()

    @asynccontextmanager
    async def _get_connection(self):
        """
        Context manager for database connections with automatic cleanup.

        Yields:
            asyncpg.Connection: Database connection

        Raises:
            DatabaseConnectionError: If connection fails
        """
        if not self._pool:
            raise DatabaseConnectionError("Repository not initialized. Call initialize() first.")

        conn = None
        try:
            conn = await self._pool.acquire()
            yield conn
        except Exception as e:
            self.logger.error(f"Database connection error: {e}")
            raise DatabaseConnectionError(f"Failed to get database connection: {e}") from e
        finally:
            if conn:
                await self._pool.release(conn)

    async def _setup_database(self):
        """Set up database tables with proper indexes and constraints."""
        async with self._get_connection() as conn:
            # Create enum types
            await conn.execute('''
                DO $$ BEGIN
                    CREATE TYPE trade_direction AS ENUM ('LONG', 'SHORT');
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            ''')

            await conn.execute('''
                DO $$ BEGIN
                    CREATE TYPE exit_reason AS ENUM ('TARGET_HIT', 'STOP_LOSS', 'MANUAL', 'TIMEOUT', 'TRAILING_STOP' , 'TECHNICAL_EXIT', 'STOP_HIT', 'MANUAL_EXIT', 'TIME_EXIT');
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            ''')

            # Create main table (original version)
            await conn.execute('''
                CREATE TABLE IF NOT EXISTS trade_positions (
                    id INT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
                    symbol VARCHAR(20) NOT NULL,
                    entry_price DECIMAL(10,4) NOT NULL CHECK(entry_price > 0),
                    quantity INTEGER NOT NULL CHECK(quantity > 0),
                    direction trade_direction NOT NULL,
                    entry_time TIMESTAMP WITH TIME ZONE NOT NULL,
                    request_id VARCHAR(255) NOT NULL UNIQUE,
                    stop_loss DECIMAL(10,4) CHECK(stop_loss > 0),
                    target DECIMAL(10,4) CHECK(target > 0),
                    is_active BOOLEAN NOT NULL DEFAULT TRUE,
                    exit_price DECIMAL(10,4) CHECK(exit_price > 0),
                    exit_time TIMESTAMP WITH TIME ZONE,
                    exit_reason exit_reason,
                    pnl DECIMAL(10,4),
                    created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    updated_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    CONSTRAINT check_exit_data CHECK(
                        (is_active = FALSE AND exit_price IS NOT NULL AND exit_time IS NOT NULL)
                        OR is_active = TRUE
                    )
                )
            ''')

            # Add new columns if they don't exist
            try:
                await conn.execute('''
                    ALTER TABLE trade_positions 
                    ADD COLUMN IF NOT EXISTS initial_stop_loss DECIMAL(10,4) CHECK(initial_stop_loss > 0)
                ''')
                self.logger.info("Added initial_stop_loss column")
            except Exception as e:
                self.logger.debug(f"initial_stop_loss column may already exist: {e}")

            try:
                await conn.execute('''
                    ALTER TABLE trade_positions 
                    ADD COLUMN IF NOT EXISTS report_bag JSONB
                ''')
                self.logger.info("Added report_bag column")
            except Exception as e:
                self.logger.debug(f"report_bag column may already exist: {e}")

            # Create indexes for better query performance (including new columns)
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_symbol ON trade_positions(symbol)",
                "CREATE INDEX IF NOT EXISTS idx_request_id ON trade_positions(request_id)",
                "CREATE INDEX IF NOT EXISTS idx_is_active ON trade_positions(is_active)",
                "CREATE INDEX IF NOT EXISTS idx_entry_time ON trade_positions(entry_time)",
                "CREATE INDEX IF NOT EXISTS idx_symbol_active ON trade_positions(symbol, is_active)",
                "CREATE INDEX IF NOT EXISTS idx_report_bag ON trade_positions USING GIN(report_bag)"
            ]

            for index_sql in indexes:
                await conn.execute(index_sql)

            # Create trigger function to update updated_at timestamp
            await conn.execute('''
                CREATE OR REPLACE FUNCTION update_updated_at_column()
                RETURNS TRIGGER AS $$
                BEGIN
                    NEW.updated_at = CURRENT_TIMESTAMP;
                    RETURN NEW;
                END;
                $$ language 'plpgsql';
            ''')

            # Create trigger
            await conn.execute('''
                DO $$
                BEGIN
                    CREATE TRIGGER update_trade_positions_updated_at
                        BEFORE UPDATE ON trade_positions
                        FOR EACH ROW
                        EXECUTE FUNCTION update_updated_at_column();
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            ''')

    def _validate_position(self, position: TradePosition) -> None:
        """
        Validate trade position data.

        Args:
            position: TradePosition to validate

        Raises:
            InvalidPositionDataError: If position data is invalid
        """
        if not position.symbol or not position.symbol.strip():
            raise InvalidPositionDataError("Symbol cannot be empty")

        if position.entry_price <= 0:
            raise InvalidPositionDataError("Entry price must be positive")

        if position.quantity <= 0:
            raise InvalidPositionDataError("Quantity must be positive")

        if not position.request_id or not position.request_id.strip():
            raise InvalidPositionDataError("Request ID cannot be empty")

        if position.stop_loss is not None and position.stop_loss <= 0:
            raise InvalidPositionDataError("Stop loss must be positive if provided")

        if position.target is not None and position.target <= 0:
            raise InvalidPositionDataError("Target must be positive if provided")

        if not position.is_active:
            if position.exit_price is None or position.exit_time is None:
                raise InvalidPositionDataError("Exit price and time required for inactive positions")

    def _row_to_position(self, row: Dict[str, Any]) -> TradePosition:
        """Convert database row to TradePosition object."""
        pos = TradePosition(
            id=row['id'],
            symbol=row['symbol'],
            entry_price=float(row['entry_price']),
            quantity=row['quantity'],
            direction=TradeDirection(row['direction']),
            entry_time=row['entry_time'],
            request_id=row['request_id'],
            stop_loss=float(row['stop_loss']) if row['stop_loss'] else None,
            target=float(row['target']) if row['target'] else None,
            is_active=row['is_active'],
            exit_price=float(row['exit_price']) if row['exit_price'] else None,
            exit_time=row['exit_time'],
            exit_reason=ExitReason(row['exit_reason']) if row['exit_reason'] else None,
            pnl=float(row['pnl']) if row['pnl'] else None,
            initial_stop_loss=float(row['initial_stop_loss']) if row['initial_stop_loss'] else None,

        )
        report_bag = row['report_bag'] if row['report_bag'] else {}
        if isinstance(report_bag, str):
            pos.report_bag = json.loads(report_bag)
        else:
            pos.report_bag = report_bag
        return pos

    def clean_report_bag(self, report_bag: Dict[str, Any]) -> Dict[str, Any]:
        """Clean report bag to ensure JSON serializability"""

        def clean_value(value):
            if isinstance(value, np.bool_):
                return bool(value)
            elif isinstance(value, np.integer):
                return int(value)
            elif isinstance(value, np.floating):
                return float(value)
            elif isinstance(value, np.ndarray):
                return value.tolist()
            elif isinstance(value, datetime):
                return value.isoformat()
            elif isinstance(value, dict):
                return {k: clean_value(v) for k, v in value.items()}
            elif isinstance(value, list):
                return [clean_value(item) for item in value]
            else:
                return value

        return clean_value(report_bag)

    async def add_position(self, position: TradePosition) -> int:
        """
        Add a new trade position to the database.

        Args:
            position: TradePosition to add

        Returns:
            int: ID of the created position

        Raises:
            InvalidPositionDataError: If position data is invalid
            TradePositionRepositoryError: If database operation fails
        """
        try:
            self._validate_position(position)
            # Clean the report bag to ensure JSON serializability
            cleaned_report_bag = self.clean_report_bag(position.report_bag)
            async with self._get_connection() as conn:
                row = await conn.fetchrow('''
                    INSERT INTO trade_positions (
                        symbol, entry_price, quantity, direction, entry_time, request_id,
                        stop_loss, target, is_active, exit_price, exit_time, exit_reason, pnl,
                        initial_stop_loss, report_bag
                    ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                    RETURNING id
                ''',
                    position.symbol.upper().strip(),
                    position.entry_price,
                    position.quantity,
                    position.direction.value,
                    position.entry_time,
                    position.request_id,
                    position.stop_loss,
                    position.target,
                    position.is_active,
                    position.exit_price,
                    position.exit_time,
                    position.exit_reason.value if position.exit_reason else None,
                    position.pnl,
                    position.initial_stop_loss,
                    json.dumps(cleaned_report_bag) if position.report_bag else None
                )

                position_id = row['id']
                self.logger.info(
                    f"Added position {position_id} for {position.symbol} (request_id: {position.request_id})")
                return position_id

        except asyncpg.UniqueViolationError as e:
            if "trade_positions_request_id_key" in str(e):
                raise TradePositionRepositoryError(
                    f"Position with request_id {position.request_id} already exists") from e
            raise TradePositionRepositoryError(f"Database constraint violation: {e}") from e
        except Exception as e:
            self.logger.error(f"Failed to add position: {e}")
            raise TradePositionRepositoryError(f"Failed to add position: {e}") from e

    async def update_position_by_id(self, position_id: int, position: TradePosition) -> bool:
        """
        Update a position by its database ID.

        Args:
            position_id: Database ID of position to update
            position: Updated position data

        Returns:
            bool: True if position was updated, False if not found

        Raises:
            InvalidPositionDataError: If position data is invalid
            TradePositionRepositoryError: If database operation fails
        """
        try:
            self._validate_position(position)

            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        symbol = $1, entry_price = $2, quantity = $3, direction = $4, entry_time = $5,
                        request_id = $6, stop_loss = $7, target = $8, is_active = $9, exit_price = $10,
                        exit_time = $11, exit_reason = $12, pnl = $13, initial_stop_loss = $14, report_bag = $15
                    WHERE id = $16
                ''',
                    position.symbol.upper().strip(),
                    position.entry_price,
                    position.quantity,
                    position.direction.value,
                    position.entry_time,
                    position.request_id,
                    position.stop_loss,
                    position.target,
                    position.is_active,
                    position.exit_price,
                    position.exit_time,
                    position.exit_reason.value if position.exit_reason else None,
                    position.pnl,
                    position.initial_stop_loss,
                    json.dumps(position.report_bag) if position.report_bag else None,
                    position_id
                )

                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated position with ID: {position_id}")
                else:
                    self.logger.warning(f"No position found with ID: {position_id}")

                return updated

        except asyncpg.UniqueViolationError as e:
            if "trade_positions_request_id_key" in str(e):
                raise TradePositionRepositoryError(
                    f"Position with request_id {position.request_id} already exists") from e
            raise TradePositionRepositoryError(f"Database constraint violation: {e}") from e
        except Exception as e:
            self.logger.error(f"Failed to update position by ID {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update position: {e}") from e

    async def update_position_by_request_id(self, request_id: str, position: TradePosition) -> bool:
        """
        Update a position by request ID.

        Args:
            request_id: Request ID of position to update
            position: Updated position data

        Returns:
            bool: True if position was updated, False if not found

        Raises:
            InvalidPositionDataError: If position data is invalid
            TradePositionRepositoryError: If database operation fails
        """
        try:
            self._validate_position(position)

            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        symbol = $1, entry_price = $2, quantity = $3, direction = $4, entry_time = $5,
                        stop_loss = $6, target = $7, is_active = $8, exit_price = $9, exit_time = $10,
                        exit_reason = $11, pnl = $12, initial_stop_loss = $13, report_bag = $14
                    WHERE request_id = $15
                ''',
                    position.symbol.upper().strip(),
                    position.entry_price,
                    position.quantity,
                    position.direction.value,
                    position.entry_time,
                    position.stop_loss,
                    position.target,
                    position.is_active,
                    position.exit_price,
                    position.exit_time,
                    position.exit_reason.value if position.exit_reason else None,
                    position.pnl,
                    position.initial_stop_loss,
                    json.dumps(position.report_bag) if position.report_bag else None,
                    request_id
                )

                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated position with request_id: {request_id}")
                else:
                    self.logger.warning(f"No position found with request_id: {request_id}")

                return updated

        except Exception as e:
            self.logger.error(f"Failed to update position by request_id {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update position: {e}") from e

    async def close_position_by_id(self, position_id: int, exit_price: float, exit_reason: ExitReason, pnl: float) -> bool:
        """
        Close a position by its database ID.

        Args:
            position_id: Database ID of position to close
            exit_price: Exit price
            exit_reason: Reason for exit
            pnl: Profit/Loss amount

        Returns:
            bool: True if position was closed, False if not found
        """
        try:
            if exit_price <= 0:
                raise InvalidPositionDataError("Exit price must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        is_active = FALSE,
                        exit_price = $1,
                        exit_time = $2,
                        exit_reason = $3,
                        pnl = $4
                    WHERE id = $5 AND is_active = TRUE
                ''',
                    exit_price,
                    datetime.now(),
                    exit_reason.value,
                    pnl,
                    position_id
                )

                closed = result == "UPDATE 1"

                if closed:
                    self.logger.info(f"Closed position with ID: {position_id}, PnL: {pnl}")
                else:
                    self.logger.warning(f"No active position found with ID: {position_id}")

                return closed

        except Exception as e:
            self.logger.error(f"Failed to close position {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to close position: {e}") from e

    async def close_position(self, request_id: str, exit_price: float, exit_reason: ExitReason, pnl: float) -> bool:
        """
        Close a position by updating exit details using request ID.

        Args:
            request_id: Request ID of position to close
            exit_price: Exit price
            exit_reason: Reason for exit
            pnl: Profit/Loss amount

        Returns:
            bool: True if position was closed, False if not found
        """
        try:
            if exit_price <= 0:
                raise InvalidPositionDataError("Exit price must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        is_active = FALSE,
                        exit_price = $1,
                        exit_time = $2,
                        exit_reason = $3,
                        pnl = $4
                    WHERE request_id = $5 AND is_active = TRUE
                ''',
                    exit_price,
                    datetime.now(),
                    exit_reason.value,
                    pnl,
                    request_id
                )

                closed = result == "UPDATE 1"

                if closed:
                    self.logger.info(f"Closed position with request_id: {request_id}, PnL: {pnl}")
                else:
                    self.logger.warning(f"No active position found with request_id: {request_id}")

                return closed

        except Exception as e:
            self.logger.error(f"Failed to close position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to close position: {e}") from e

    async def update_position_stop_loss(self, request_id: str, stop_loss: float) -> bool:
        """
        Update the stop loss price for a position.

        Args:
            request_id: The request ID of the position to update
            stop_loss: New stop loss price

        Returns:
            bool: True if update was successful, False otherwise
        """
        try:
            if stop_loss <= 0:
                raise InvalidPositionDataError("Stop loss must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        stop_loss = $1
                    WHERE request_id = $2 AND is_active = TRUE
                ''', stop_loss, request_id)

                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated stop loss for position {request_id} to {stop_loss}")
                else:
                    self.logger.warning(f"No active position found with request_id {request_id}")

                return updated

        except Exception as e:
            self.logger.error(f"Failed to update stop loss for position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update stop loss: {e}") from e

    async def get_position_by_request_id(self, request_id: str) -> Optional[TradePosition]:
        """
        Get position by request ID.

        Args:
            request_id: Request ID to search for

        Returns:
            Optional[TradePosition]: Position if found, None otherwise
        """
        try:
            async with self._get_connection() as conn:
                row = await conn.fetchrow('SELECT * FROM trade_positions WHERE request_id = $1', request_id)

                if row:
                    return self._row_to_position(dict(row))
                return None

        except Exception as e:
            self.logger.error(f"Failed to get position by request_id {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to get position: {e}") from e

    async def get_position_by_id(self, position_id: int) -> Optional[TradePosition]:
        """Get position by ID."""
        try:
            async with self._get_connection() as conn:
                row = await conn.fetchrow('SELECT * FROM trade_positions WHERE id = $1', position_id)

                if row:
                    return self._row_to_position(dict(row))
                return None

        except Exception as e:
            self.logger.error(f"Failed to get position by id {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to get position: {e}") from e

    async def get_positions_by_ids(self, position_ids: List[int]) -> List[TradePosition]:
        """
        Get multiple positions by their database IDs.

        Args:
            position_ids: List of database IDs to retrieve

        Returns:
            List[TradePosition]: List of positions found
        """
        if not position_ids:
            return []

        try:
            async with self._get_connection() as conn:
                rows = await conn.fetch('SELECT * FROM trade_positions WHERE id = ANY($1)', position_ids)
                return [self._row_to_position(dict(row)) for row in rows]

        except Exception as e:
            self.logger.error(f"Failed to get positions by IDs {position_ids}: {e}")
            raise TradePositionRepositoryError(f"Failed to get positions: {e}") from e

    async def exists_by_id(self, position_id: int) -> bool:
        """
        Check if a position exists by its database ID.

        Args:
            position_id: Database ID to check

        Returns:
            bool: True if position exists
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.fetchval('SELECT 1 FROM trade_positions WHERE id = $1 LIMIT 1', position_id)
                return result is not None

        except Exception as e:
            self.logger.error(f"Failed to check existence of position {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to check position existence: {e}") from e

    async def exists_by_request_id(self, request_id: str) -> bool:
        """
        Check if a position exists by its request ID.

        Args:
            request_id: Request ID to check

        Returns:
            bool: True if position exists
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.fetchval('SELECT 1 FROM trade_positions WHERE request_id = $1 LIMIT 1', request_id)
                return result is not None

        except Exception as e:
            self.logger.error(f"Failed to check existence of request_id {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to check position existence: {e}") from e

    async def get_all_positions(self, limit: Optional[int] = None, offset: int = 0) -> List[TradePosition]:
        """
        Get all positions with optional pagination.

        Args:
            limit: Maximum number of positions to return
            offset: Number of positions to skip

        Returns:
            List[TradePosition]: List of positions
        """
        try:
            async with self._get_connection() as conn:
                if limit is not None:
                    rows = await conn.fetch(
                        'SELECT * FROM trade_positions ORDER BY entry_time DESC LIMIT $1 OFFSET $2',
                        limit, offset
                    )
                else:
                    rows = await conn.fetch('SELECT * FROM trade_positions ORDER BY entry_time DESC')

                return [self._row_to_position(dict(row)) for row in rows]

        except Exception as e:
            self.logger.error(f"Failed to get all positions: {e}")
            raise TradePositionRepositoryError(f"Failed to get positions: {e}") from e

    async def get_active_positions(self, symbol: Optional[str] = None) -> List[TradePosition]:
        """
        Get all active positions, optionally filtered by symbol.

        Args:
            symbol: Optional symbol filter

        Returns:
            List[TradePosition]: List of active positions
        """
        try:
            async with self._get_connection() as conn:
                if symbol:
                    rows = await conn.fetch('''
                        SELECT * FROM trade_positions
                        WHERE symbol = $1 AND is_active = TRUE
                        ORDER BY entry_time DESC
                    ''', symbol.upper().strip())
                else:
                    rows = await conn.fetch('''
                        SELECT * FROM trade_positions
                        WHERE is_active = TRUE
                        ORDER BY entry_time DESC
                    ''')

                return [self._row_to_position(dict(row)) for row in rows]

        except Exception as e:
            self.logger.error(f"Failed to get active positions: {e}")
            raise TradePositionRepositoryError(f"Failed to get active positions: {e}") from e

    async def has_active_position(self, symbol: str) -> bool:
        """
        Check if there's an active position for a symbol.

        Args:
            symbol: Symbol to check

        Returns:
            bool: True if active position exists
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.fetchval('''
                    SELECT 1 FROM trade_positions
                    WHERE symbol = $1 AND is_active = TRUE
                    LIMIT 1
                ''', symbol.upper().strip())

                return result is not None

        except Exception as e:
            self.logger.error(f"Failed to check active position for {symbol}: {e}")
            raise TradePositionRepositoryError(f"Failed to check active position: {e}") from e

    async def update_report_bag(self, request_id: str, report_bag: dict) -> bool:
        """
        Update the report bag for a position.

        Args:
            request_id: The request ID of the position to update
            report_bag: New report bag data

        Returns:
            bool: True if update was successful, False otherwise
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.execute('''
                    UPDATE trade_positions SET
                        report_bag = $1
                    WHERE request_id = $2
                ''', json.dumps(report_bag), request_id)

                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated report bag for position {request_id}")
                else:
                    self.logger.warning(f"No position found with request_id {request_id}")

                return updated

        except Exception as e:
            self.logger.error(f"Failed to update report bag for position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update report bag: {e}") from e

    async def get_position_statistics(self, symbol: Optional[str] = None) -> dict:
        """
        Get position statistics.

        Args:
            symbol: Optional symbol filter

        Returns:
            dict: Statistics including total trades, win rate, total PnL, etc.
        """
        try:
            async with self._get_connection() as conn:
                if symbol:
                    row = await conn.fetchrow('''
                        SELECT
                            COUNT(*) as total_trades,
                            SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END) as closed_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
                            SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END) as total_pnl,
                            AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as avg_pnl,
                            MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_profit,
                            MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_loss
                        FROM trade_positions
                        WHERE symbol = $1
                    ''', symbol.upper().strip())
                else:
                    row = await conn.fetchrow('''
                        SELECT
                            COUNT(*) as total_trades,
                            SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END) as closed_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
                            SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END) as total_pnl,
                            AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as avg_pnl,
                            MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_profit,
                            MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_loss
                        FROM trade_positions
                    ''')

                stats = {
                    'total_trades': row['total_trades'] or 0,
                    'closed_trades': row['closed_trades'] or 0,
                    'active_trades': (row['total_trades'] or 0) - (row['closed_trades'] or 0),
                    'winning_trades': row['winning_trades'] or 0,
                    'losing_trades': row['losing_trades'] or 0,
                    'total_pnl': float(row['total_pnl'] or 0.0),
                    'avg_pnl': float(row['avg_pnl'] or 0.0),
                    'max_profit': float(row['max_profit'] or 0.0),
                    'max_loss': float(row['max_loss'] or 0.0),
                    'win_rate': (row['winning_trades'] or 0) / max(row['closed_trades'] or 1, 1) * 100
                }

                return stats

        except Exception as e:
            self.logger.error(f"Failed to get statistics: {e}")
            raise TradePositionRepositoryError(f"Failed to get statistics: {e}") from e

    async def get_today_position_statistics(self, symbol: Optional[str] = None) -> dict:
        """
        Get position statistics for positions opened today.

        Args:
            symbol: Optional symbol filter

        Returns:
            dict: Statistics for today's trades
        """
        try:
            async with self._get_connection() as conn:
                if symbol:
                    row = await conn.fetchrow('''
                        SELECT
                            COUNT(*) as total_trades,
                            SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END) as closed_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
                            SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END) as total_pnl,
                            AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as avg_pnl,
                            MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_profit,
                            MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_loss
                        FROM trade_positions
                        WHERE symbol = $1 AND entry_time::date = CURRENT_DATE
                    ''', symbol.upper().strip())
                else:
                    row = await conn.fetchrow('''
                        SELECT
                            COUNT(*) as total_trades,
                            SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END) as closed_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                            SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
                            SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END) as total_pnl,
                            AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as avg_pnl,
                            MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_profit,
                            MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END) as max_loss
                        FROM trade_positions
                        WHERE entry_time::date = CURRENT_DATE
                    ''')

                stats = {
                    'total_trades': row['total_trades'] or 0,
                    'closed_trades': row['closed_trades'] or 0,
                    'active_trades': (row['total_trades'] or 0) - (row['closed_trades'] or 0),
                    'winning_trades': row['winning_trades'] or 0,
                    'losing_trades': row['losing_trades'] or 0,
                    'total_pnl': float(row['total_pnl'] or 0.0),
                    'avg_pnl': float(row['avg_pnl'] or 0.0),
                    'max_profit': float(row['max_profit'] or 0.0),
                    'max_loss': float(row['max_loss'] or 0.0),
                    'win_rate': (row['winning_trades'] or 0) / max(row['closed_trades'] or 1, 1) * 100
                }

                return stats

        except Exception as e:
            self.logger.error(f"Failed to get today's statistics: {e}")
            raise TradePositionRepositoryError(f"Failed to get today's statistics: {e}") from e

    async def delete_position_by_id(self, position_id: int) -> bool:
        """
        Delete a position by its database ID (use with caution).

        Args:
            position_id: Database ID of position to delete

        Returns:
            bool: True if position was deleted
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.execute('DELETE FROM trade_positions WHERE id = $1', position_id)
                deleted = result == "DELETE 1"

                if deleted:
                    self.logger.warning(f"Deleted position with ID: {position_id}")

                return deleted

        except Exception as e:
            self.logger.error(f"Failed to delete position {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to delete position: {e}") from e

    async def delete_position(self, request_id: str) -> bool:
        """
        Delete a position by request ID (use with caution).

        Args:
            request_id: Request ID of position to delete

        Returns:
            bool: True if position was deleted
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.execute('DELETE FROM trade_positions WHERE request_id = $1', request_id)
                deleted = result == "DELETE 1"

                if deleted:
                    self.logger.warning(f"Deleted position with request_id: {request_id}")

                return deleted

        except Exception as e:
            self.logger.error(f"Failed to delete position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to delete position: {e}") from e

    async def health_check(self) -> dict:
        """
        Perform health check on the database.

        Returns:
            dict: Health check results
        """
        try:
            async with self._get_connection() as conn:
                # Get table info
                total_positions = await conn.fetchval("SELECT COUNT(*) FROM trade_positions")
                active_positions = await conn.fetchval("SELECT COUNT(*) FROM trade_positions WHERE is_active = TRUE")

                # Check if we can perform basic operations
                await conn.fetchval("SELECT 1")

                return {
                    'connection_string': self.connection_string,
                    'total_positions': total_positions,
                    'active_positions': active_positions,
                    'connection_status': 'healthy'
                }

        except Exception as e:
            self.logger.error(f"Health check failed: {e}")
            return {
                'connection_string': self.connection_string,
                'connection_status': 'unhealthy',
                'error': str(e)
            }


# Usage example:
async def main():
    repo = TradePositionRepository("postgresql://user:password@localhost:5432/trading_db")
    await repo.initialize()

    try:
        # Your operations here
        pass
    finally:
        await repo.close()

# import logging
# import sqlite3
# from contextlib import contextmanager
# from datetime import datetime
# from pathlib import Path
# from typing import List, Optional, Union
# from dataclasses import asdict
#
# from data.models import TradePosition, TradeDirection, ExitReason
#
#
# class TradePositionRepositoryError(Exception):
#     """Base exception for TradePositionRepository errors."""
#     pass
#
#
# class DatabaseConnectionError(TradePositionRepositoryError):
#     """Raised when database connection fails."""
#     pass
#
#
# class PositionNotFoundError(TradePositionRepositoryError):
#     """Raised when a position is not found."""
#     pass
#
#
# class InvalidPositionDataError(TradePositionRepositoryError):
#     """Raised when position data is invalid."""
#     pass
#
#
# class TradePositionRepository:
#     """
#     Repository for managing trade positions in SQLite database.
#
#     This class provides thread-safe database operations for trade positions
#     with proper error handling, logging, and data validation.
#     """
#
#     def __init__(self, db_path: Union[str, Path], logger: Optional[logging.Logger] = None):
#         """
#         Initialize the repository with database path and optional logger.
#
#         Args:
#             db_path: Path to SQLite database file
#             logger: Optional logger instance. If None, creates a default logger.
#
#         Raises:
#             DatabaseConnectionError: If database setup fails
#         """
#         self.db_path = Path(db_path)
#         self.logger = logger or self._setup_default_logger()
#
#         try:
#             self._setup_database()
#             self.logger.info(f"TradePositionRepository initialized with database: {self.db_path}")
#         except Exception as e:
#             self.logger.error(f"Failed to initialize repository: {e}")
#             raise DatabaseConnectionError(f"Database initialization failed: {e}") from e
#
#     def _setup_default_logger(self) -> logging.Logger:
#         """Set up default logger if none provided."""
#         logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
#         if not logger.handlers:
#             handler = logging.StreamHandler()
#             formatter = logging.Formatter(
#                 '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
#             )
#             handler.setFormatter(formatter)
#             logger.addHandler(handler)
#             logger.setLevel(logging.INFO)
#         return logger
#
#     @contextmanager
#     def _get_connection(self):
#         """
#         Context manager for database connections with automatic cleanup.
#
#         Yields:
#             sqlite3.Connection: Database connection
#
#         Raises:
#             DatabaseConnectionError: If connection fails
#         """
#         conn = None
#         try:
#             conn = sqlite3.connect(
#                 self.db_path,
#                 timeout=30.0,  # 30 second timeout
#                 check_same_thread=False  # Allow multi-threading
#             )
#             conn.execute("PRAGMA foreign_keys = ON")  # Enable foreign key constraints
#             conn.execute("PRAGMA journal_mode = WAL")  # Better concurrency
#             yield conn
#         except sqlite3.Error as e:
#             self.logger.error(f"Database connection error: {e}")
#             if conn:
#                 conn.rollback()
#             raise DatabaseConnectionError(f"Failed to connect to database: {e}") from e
#         finally:
#             if conn:
#                 conn.close()
#
#     def _setup_database(self):
#         """Set up database tables with proper indexes and constraints."""
#         with self._get_connection() as conn:
#             cursor = conn.cursor()
#
#             # Create main table
#             cursor.execute('''
#                 CREATE TABLE IF NOT EXISTS trade_positions (
#                     id INTEGER PRIMARY KEY AUTOINCREMENT,
#                     symbol TEXT NOT NULL,
#                     entry_price REAL NOT NULL CHECK(entry_price > 0),
#                     quantity INTEGER NOT NULL CHECK(quantity > 0),
#                     direction TEXT NOT NULL CHECK(direction IN ('LONG', 'SHORT')),
#                     entry_time TEXT NOT NULL,
#                     request_id TEXT NOT NULL,
#                     stop_loss REAL CHECK(stop_loss > 0),
#                     target REAL CHECK(target > 0),
#                     is_active INTEGER NOT NULL DEFAULT 1 CHECK(is_active IN (0, 1)),
#                     exit_price REAL CHECK(exit_price > 0),
#                     exit_time TEXT,
#                     exit_reason TEXT CHECK(exit_reason IN ('TARGET_HIT', 'STOP_LOSS', 'MANUAL', 'TIMEOUT')),
#                     pnl REAL,
#                     created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
#                     updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
#                     UNIQUE(request_id),
#                     CHECK((is_active = 0 AND exit_price IS NOT NULL AND exit_time IS NOT NULL) OR is_active = 1)
#                 )
#             ''')
#
#             # Create indexes for better query performance
#             cursor.execute('CREATE INDEX IF NOT EXISTS idx_symbol ON trade_positions(symbol)')
#             cursor.execute('CREATE INDEX IF NOT EXISTS idx_request_id ON trade_positions(request_id)')
#             cursor.execute('CREATE INDEX IF NOT EXISTS idx_is_active ON trade_positions(is_active)')
#             cursor.execute('CREATE INDEX IF NOT EXISTS idx_entry_time ON trade_positions(entry_time)')
#             cursor.execute('CREATE INDEX IF NOT EXISTS idx_symbol_active ON trade_positions(symbol, is_active)')
#
#             # Create trigger to update updated_at timestamp
#             cursor.execute('''
#                 CREATE TRIGGER IF NOT EXISTS update_timestamp
#                 AFTER UPDATE ON trade_positions
#                 BEGIN
#                     UPDATE trade_positions SET updated_at = CURRENT_TIMESTAMP WHERE id = NEW.id;
#                 END
#             ''')
#
#             conn.commit()
#
#     def _validate_position(self, position: TradePosition) -> None:
#         """
#         Validate trade position data.
#
#         Args:
#             position: TradePosition to validate
#
#         Raises:
#             InvalidPositionDataError: If position data is invalid
#         """
#         if not position.symbol or not position.symbol.strip():
#             raise InvalidPositionDataError("Symbol cannot be empty")
#
#         if position.entry_price <= 0:
#             raise InvalidPositionDataError("Entry price must be positive")
#
#         if position.quantity <= 0:
#             raise InvalidPositionDataError("Quantity must be positive")
#
#         if not position.request_id or not position.request_id.strip():
#             raise InvalidPositionDataError("Request ID cannot be empty")
#
#         if position.stop_loss is not None and position.stop_loss <= 0:
#             raise InvalidPositionDataError("Stop loss must be positive if provided")
#
#         if position.target is not None and position.target <= 0:
#             raise InvalidPositionDataError("Target must be positive if provided")
#
#         if not position.is_active:
#             if position.exit_price is None or position.exit_time is None:
#                 raise InvalidPositionDataError("Exit price and time required for inactive positions")
#
#     def _row_to_position(self, row: tuple) -> TradePosition:
#         """Convert database row to TradePosition object."""
#         return TradePosition(
#             id=row[0],  # Include database ID
#             symbol=row[1],
#             entry_price=row[2],
#             quantity=row[3],
#             direction=TradeDirection(row[4]),
#             entry_time=datetime.fromisoformat(row[5]),
#             request_id=row[6],
#             stop_loss=row[7],
#             target=row[8],
#             is_active=bool(row[9]),
#             exit_price=row[10],
#             exit_time=datetime.fromisoformat(row[11]) if row[11] else None,
#             exit_reason=ExitReason(row[12]) if row[12] else None,
#             pnl=row[13]
#         )
#
#     def add_position(self, position: TradePosition) -> int:
#         """
#         Add a new trade position to the database.
#
#         Args:
#             position: TradePosition to add
#
#         Returns:
#             int: ID of the created position
#
#         Raises:
#             InvalidPositionDataError: If position data is invalid
#             TradePositionRepositoryError: If database operation fails
#         """
#         try:
#             self._validate_position(position)
#
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     INSERT INTO trade_positions (
#                         symbol, entry_price, quantity, direction, entry_time, request_id,
#                         stop_loss, target, is_active, exit_price, exit_time, exit_reason, pnl
#                     ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
#                 ''', (
#                     position.symbol.upper().strip(),
#                     position.entry_price,
#                     position.quantity,
#                     position.direction.value,
#                     position.entry_time.isoformat(),
#                     position.request_id,
#                     position.stop_loss,
#                     position.target,
#                     int(position.is_active),
#                     position.exit_price,
#                     position.exit_time.isoformat() if position.exit_time else None,
#                     position.exit_reason.value if position.exit_reason else None,
#                     position.pnl
#                 ))
#
#                 position_id = cursor.lastrowid
#                 conn.commit()
#
#                 self.logger.info(
#                     f"Added position {position_id} for {position.symbol} (request_id: {position.request_id})")
#                 return position_id
#
#         except sqlite3.IntegrityError as e:
#             if "UNIQUE constraint failed: trade_positions.request_id" in str(e):
#                 raise TradePositionRepositoryError(
#                     f"Position with request_id {position.request_id} already exists") from e
#             raise TradePositionRepositoryError(f"Database constraint violation: {e}") from e
#         except Exception as e:
#             self.logger.error(f"Failed to add position: {e}")
#             raise TradePositionRepositoryError(f"Failed to add position: {e}") from e
#
#     def update_position_by_id(self, position_id: int, position: TradePosition) -> bool:
#         """
#         Update a position by its database ID.
#
#         Args:
#             position_id: Database ID of position to update
#             position: Updated position data
#
#         Returns:
#             bool: True if position was updated, False if not found
#
#         Raises:
#             InvalidPositionDataError: If position data is invalid
#             TradePositionRepositoryError: If database operation fails
#         """
#         try:
#             self._validate_position(position)
#
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     UPDATE trade_positions SET
#                         symbol = ?, entry_price = ?, quantity = ?, direction = ?, entry_time = ?,
#                         request_id = ?, stop_loss = ?, target = ?, is_active = ?, exit_price = ?,
#                         exit_time = ?, exit_reason = ?, pnl = ?
#                     WHERE id = ?
#                 ''', (
#                     position.symbol.upper().strip(),
#                     position.entry_price,
#                     position.quantity,
#                     position.direction.value,
#                     position.entry_time.isoformat(),
#                     position.request_id,
#                     position.stop_loss,
#                     position.target,
#                     int(position.is_active),
#                     position.exit_price,
#                     position.exit_time.isoformat() if position.exit_time else None,
#                     position.exit_reason.value if position.exit_reason else None,
#                     position.pnl,
#                     position_id
#                 ))
#
#                 updated = cursor.rowcount > 0
#                 conn.commit()
#
#                 if updated:
#                     self.logger.info(f"Updated position with ID: {position_id}")
#                 else:
#                     self.logger.warning(f"No position found with ID: {position_id}")
#
#                 return updated
#
#         except sqlite3.IntegrityError as e:
#             if "UNIQUE constraint failed: trade_positions.request_id" in str(e):
#                 raise TradePositionRepositoryError(
#                     f"Position with request_id {position.request_id} already exists") from e
#             raise TradePositionRepositoryError(f"Database constraint violation: {e}") from e
#         except Exception as e:
#             self.logger.error(f"Failed to update position by ID {position_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to update position: {e}") from e
#
#     def update_position_by_request_id(self, request_id: str, position: TradePosition) -> bool:
#         """
#         Update a position by request ID.
#
#         Args:
#             request_id: Request ID of position to update
#             position: Updated position data
#
#         Returns:
#             bool: True if position was updated, False if not found
#
#         Raises:
#             InvalidPositionDataError: If position data is invalid
#             TradePositionRepositoryError: If database operation fails
#         """
#         try:
#             self._validate_position(position)
#
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     UPDATE trade_positions SET
#                         symbol = ?, entry_price = ?, quantity = ?, direction = ?, entry_time = ?,
#                         stop_loss = ?, target = ?, is_active = ?, exit_price = ?, exit_time = ?,
#                         exit_reason = ?, pnl = ?
#                     WHERE request_id = ?
#                 ''', (
#                     position.symbol.upper().strip(),
#                     position.entry_price,
#                     position.quantity,
#                     position.direction.value,
#                     position.entry_time.isoformat(),
#                     position.stop_loss,
#                     position.target,
#                     int(position.is_active),
#                     position.exit_price,
#                     position.exit_time.isoformat() if position.exit_time else None,
#                     position.exit_reason.value if position.exit_reason else None,
#                     position.pnl,
#                     request_id
#                 ))
#
#                 updated = cursor.rowcount > 0
#                 conn.commit()
#
#                 if updated:
#                     self.logger.info(f"Updated position with request_id: {request_id}")
#                 else:
#                     self.logger.warning(f"No position found with request_id: {request_id}")
#
#                 return updated
#
#         except Exception as e:
#             self.logger.error(f"Failed to update position by request_id {request_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to update position: {e}") from e
#
#     def close_position_by_id(self, position_id: int, exit_price: float, exit_reason: ExitReason, pnl: float) -> bool:
#         """
#         Close a position by its database ID.
#
#         Args:
#             position_id: Database ID of position to close
#             exit_price: Exit price
#             exit_reason: Reason for exit
#             pnl: Profit/Loss amount
#
#         Returns:
#             bool: True if position was closed, False if not found
#         """
#         try:
#             if exit_price <= 0:
#                 raise InvalidPositionDataError("Exit price must be positive")
#
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     UPDATE trade_positions SET
#                         is_active = 0,
#                         exit_price = ?,
#                         exit_time = ?,
#                         exit_reason = ?,
#                         pnl = ?
#                     WHERE id = ? AND is_active = 1
#                 ''', (
#                     exit_price,
#                     datetime.now().isoformat(),
#                     exit_reason.value,
#                     pnl,
#                     position_id
#                 ))
#
#                 closed = cursor.rowcount > 0
#                 conn.commit()
#
#                 if closed:
#                     self.logger.info(f"Closed position with ID: {position_id}, PnL: {pnl}")
#                 else:
#                     self.logger.warning(f"No active position found with ID: {position_id}")
#
#                 return closed
#
#         except Exception as e:
#             self.logger.error(f"Failed to close position {position_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to close position: {e}") from e
#
#     def close_position(self, request_id: str, exit_price: float, exit_reason: ExitReason, pnl: float) -> bool:
#         """
#         Close a position by updating exit details using request ID.
#
#         Args:
#             request_id: Request ID of position to close
#             exit_price: Exit price
#             exit_reason: Reason for exit
#             pnl: Profit/Loss amount
#
#         Returns:
#             bool: True if position was closed, False if not found
#         """
#         try:
#             if exit_price <= 0:
#                 raise InvalidPositionDataError("Exit price must be positive")
#
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     UPDATE trade_positions SET
#                         is_active = 0,
#                         exit_price = ?,
#                         exit_time = ?,
#                         exit_reason = ?,
#                         pnl = ?
#                     WHERE request_id = ? AND is_active = 1
#                 ''', (
#                     exit_price,
#                     datetime.now().isoformat(),
#                     exit_reason.value,
#                     pnl,
#                     request_id
#                 ))
#
#                 closed = cursor.rowcount > 0
#                 conn.commit()
#
#                 if closed:
#                     self.logger.info(f"Closed position with request_id: {request_id}, PnL: {pnl}")
#                 else:
#                     self.logger.warning(f"No active position found with request_id: {request_id}")
#
#                 return closed
#
#         except Exception as e:
#             self.logger.error(f"Failed to close position {request_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to close position: {e}") from e
#
#     def get_position_by_request_id(self, request_id: str) -> Optional[TradePosition]:
#         """
#         Get position by request ID.
#
#         Args:
#             request_id: Request ID to search for
#
#         Returns:
#             Optional[TradePosition]: Position if found, None otherwise
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('SELECT * FROM trade_positions WHERE request_id = ?', (request_id,))
#                 row = cursor.fetchone()
#
#                 if row:
#                     return self._row_to_position(row)
#                 return None
#
#         except Exception as e:
#             self.logger.error(f"Failed to get position by request_id {request_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to get position: {e}") from e
#
#     def get_position_by_id(self, position_id: int) -> Optional[TradePosition]:
#         """Get position by ID."""
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('SELECT * FROM trade_positions WHERE id = ?', (position_id,))
#                 row = cursor.fetchone()
#
#                 if row:
#                     return self._row_to_position(row)
#                 return None
#
#         except Exception as e:
#             self.logger.error(f"Failed to get position by id {position_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to get position: {e}") from e
#
#     def get_positions_by_ids(self, position_ids: List[int]) -> List[TradePosition]:
#         """
#         Get multiple positions by their database IDs.
#
#         Args:
#             position_ids: List of database IDs to retrieve
#
#         Returns:
#             List[TradePosition]: List of positions found
#         """
#         if not position_ids:
#             return []
#
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 placeholders = ','.join('?' * len(position_ids))
#                 cursor.execute(f'SELECT * FROM trade_positions WHERE id IN ({placeholders})', position_ids)
#                 rows = cursor.fetchall()
#
#                 return [self._row_to_position(row) for row in rows]
#
#         except Exception as e:
#             self.logger.error(f"Failed to get positions by IDs {position_ids}: {e}")
#             raise TradePositionRepositoryError(f"Failed to get positions: {e}") from e
#
#     def exists_by_id(self, position_id: int) -> bool:
#         """
#         Check if a position exists by its database ID.
#
#         Args:
#             position_id: Database ID to check
#
#         Returns:
#             bool: True if position exists
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('SELECT 1 FROM trade_positions WHERE id = ? LIMIT 1', (position_id,))
#                 return cursor.fetchone() is not None
#
#         except Exception as e:
#             self.logger.error(f"Failed to check existence of position {position_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to check position existence: {e}") from e
#
#     def exists_by_request_id(self, request_id: str) -> bool:
#         """
#         Check if a position exists by its request ID.
#
#         Args:
#             request_id: Request ID to check
#
#         Returns:
#             bool: True if position exists
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('SELECT 1 FROM trade_positions WHERE request_id = ? LIMIT 1', (request_id,))
#                 return cursor.fetchone() is not None
#
#         except Exception as e:
#             self.logger.error(f"Failed to check existence of request_id {request_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to check position existence: {e}") from e
#
#     def get_all_positions(self, limit: Optional[int] = None, offset: int = 0) -> List[TradePosition]:
#         """
#         Get all positions with optional pagination.
#
#         Args:
#             limit: Maximum number of positions to return
#             offset: Number of positions to skip
#
#         Returns:
#             List[TradePosition]: List of positions
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 query = 'SELECT * FROM trade_positions ORDER BY entry_time DESC'
#                 params = []
#
#                 if limit is not None:
#                     query += ' LIMIT ? OFFSET ?'
#                     params = [limit, offset]
#
#                 cursor.execute(query, params)
#                 rows = cursor.fetchall()
#
#                 return [self._row_to_position(row) for row in rows]
#
#         except Exception as e:
#             self.logger.error(f"Failed to get all positions: {e}")
#             raise TradePositionRepositoryError(f"Failed to get positions: {e}") from e
#
#     def get_active_positions(self, symbol: Optional[str] = None) -> List[TradePosition]:
#         """
#         Get all active positions, optionally filtered by symbol.
#
#         Args:
#             symbol: Optional symbol filter
#
#         Returns:
#             List[TradePosition]: List of active positions
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#
#                 if symbol:
#                     cursor.execute('''
#                         SELECT * FROM trade_positions
#                         WHERE symbol = ? AND is_active = 1
#                         ORDER BY entry_time DESC
#                     ''', (symbol.upper().strip(),))
#                 else:
#                     cursor.execute('''
#                         SELECT * FROM trade_positions
#                         WHERE is_active = 1
#                         ORDER BY entry_time DESC
#                     ''')
#
#                 rows = cursor.fetchall()
#                 return [self._row_to_position(row) for row in rows]
#
#         except Exception as e:
#             self.logger.error(f"Failed to get active positions: {e}")
#             raise TradePositionRepositoryError(f"Failed to get active positions: {e}") from e
#
#     def has_active_position(self, symbol: str) -> bool:
#         """
#         Check if there's an active position for a symbol.
#
#         Args:
#             symbol: Symbol to check
#
#         Returns:
#             bool: True if active position exists
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('''
#                     SELECT 1 FROM trade_positions
#                     WHERE symbol = ? AND is_active = 1
#                     LIMIT 1
#                 ''', (symbol.upper().strip(),))
#
#                 return cursor.fetchone() is not None
#
#         except Exception as e:
#             self.logger.error(f"Failed to check active position for {symbol}: {e}")
#             raise TradePositionRepositoryError(f"Failed to check active position: {e}") from e
#
#     def get_position_statistics(self, symbol: Optional[str] = None) -> dict:
#         """
#         Get position statistics.
#
#         Args:
#             symbol: Optional symbol filter
#
#         Returns:
#             dict: Statistics including total trades, win rate, total PnL, etc.
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#
#                 base_query = '''
#                     SELECT
#                         COUNT(*) as total_trades,
#                         SUM(CASE WHEN is_active = 0 THEN 1 ELSE 0 END) as closed_trades,
#                         SUM(CASE WHEN is_active = 0 AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
#                         SUM(CASE WHEN is_active = 0 AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
#                         SUM(CASE WHEN is_active = 0 THEN pnl ELSE 0 END) as total_pnl,
#                         AVG(CASE WHEN is_active = 0 THEN pnl ELSE NULL END) as avg_pnl,
#                         MAX(CASE WHEN is_active = 0 THEN pnl ELSE NULL END) as max_profit,
#                         MIN(CASE WHEN is_active = 0 THEN pnl ELSE NULL END) as max_loss
#                     FROM trade_positions
#                 '''
#
#                 if symbol:
#                     cursor.execute(base_query + ' WHERE symbol = ?', (symbol.upper().strip(),))
#                 else:
#                     cursor.execute(base_query)
#
#                 row = cursor.fetchone()
#
#                 stats = {
#                     'total_trades': row[0] or 0,
#                     'closed_trades': row[1] or 0,
#                     'active_trades': (row[0] or 0) - (row[1] or 0),
#                     'winning_trades': row[2] or 0,
#                     'losing_trades': row[3] or 0,
#                     'total_pnl': row[4] or 0.0,
#                     'avg_pnl': row[5] or 0.0,
#                     'max_profit': row[6] or 0.0,
#                     'max_loss': row[7] or 0.0,
#                     'win_rate': (row[2] or 0) / max(row[1] or 1, 1) * 100
#                 }
#
#                 return stats
#
#         except Exception as e:
#             self.logger.error(f"Failed to get statistics: {e}")
#             raise TradePositionRepositoryError(f"Failed to get statistics: {e}") from e
#
#     def delete_position_by_id(self, position_id: int) -> bool:
#         """
#         Delete a position by its database ID (use with caution).
#
#         Args:
#             position_id: Database ID of position to delete
#
#         Returns:
#             bool: True if position was deleted
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('DELETE FROM trade_positions WHERE id = ?', (position_id,))
#                 deleted = cursor.rowcount > 0
#                 conn.commit()
#
#                 if deleted:
#                     self.logger.warning(f"Deleted position with ID: {position_id}")
#
#                 return deleted
#
#         except Exception as e:
#             self.logger.error(f"Failed to delete position {position_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to delete position: {e}") from e
#
#     def delete_position(self, request_id: str) -> bool:
#         """
#         Delete a position by request ID (use with caution).
#
#         Args:
#             request_id: Request ID of position to delete
#
#         Returns:
#             bool: True if position was deleted
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#                 cursor.execute('DELETE FROM trade_positions WHERE request_id = ?', (request_id,))
#                 deleted = cursor.rowcount > 0
#                 conn.commit()
#
#                 if deleted:
#                     self.logger.warning(f"Deleted position with request_id: {request_id}")
#
#                 return deleted
#
#         except Exception as e:
#             self.logger.error(f"Failed to delete position {request_id}: {e}")
#             raise TradePositionRepositoryError(f"Failed to delete position: {e}") from e
#
#     def health_check(self) -> dict:
#         """
#         Perform health check on the database.
#
#         Returns:
#             dict: Health check results
#         """
#         try:
#             with self._get_connection() as conn:
#                 cursor = conn.cursor()
#
#                 # Check table integrity
#                 cursor.execute("PRAGMA integrity_check")
#                 integrity_result = cursor.fetchone()[0]
#
#                 # Get table info
#                 cursor.execute("SELECT COUNT(*) FROM trade_positions")
#                 total_positions = cursor.fetchone()[0]
#
#                 cursor.execute("SELECT COUNT(*) FROM trade_positions WHERE is_active = 1")
#                 active_positions = cursor.fetchone()[0]
#
#                 return {
#                     'database_path': str(self.db_path),
#                     'integrity_check': integrity_result,
#                     'total_positions': total_positions,
#                     'active_positions': active_positions,
#                     'connection_status': 'healthy'
#                 }
#
#         except Exception as e:
#             self.logger.error(f"Health check failed: {e}")
#             return {
#                 'database_path': str(self.db_path),
#                 'connection_status': 'unhealthy',
#                 'error': str(e)
#             }

#example usage:


async def example_usage():
    # Initialize repository
    repo = TradePositionRepository()

    try:
        # Initialize the connection pool
        await repo.initialize()

        # # Create a sample position
        # position = TradePosition()
        #
        # position.symbol="AAPL"
        # position.entry_price=150.25
        # position.quantity=100
        # position.direction=TradeDirection.LONG
        # position.entry_time=datetime.now()
        # position.request_id="order_12989856"
        # position.stop_loss=145.00
        # position.target=160.00
        # position.is_active=True
        # position.initial_stop_loss=143.00  # Initial stop loss before any trailing
        # position.report_bag={"strategy": "momentum", "confidence": 0.85, "risk_level": "medium"}
        #
        # # 1. Add a new position
        # position_id = await repo.add_position(position)
        # print(f"Added position with ID: {position_id}")
        #
        # # 2. Check if position exists
        # exists = await repo.exists_by_request_id("order_123456")
        # print(f"Position exists: {exists}")

        # 3. Get position by request ID
        retrieved_position = await repo.get_position_by_request_id("48ead687-a406-49b4-a5a5-0920338ff294")
        if retrieved_position:
            print(f"Retrieved position: {retrieved_position.symbol} @ ${retrieved_position.entry_price}")
            print(f"Initial stop loss: ${retrieved_position.initial_stop_loss}")
            print(f"Report bag: {retrieved_position.report_bag}")
        entry_candle_low = retrieved_position.report_bag.get("entry_candle", {}).get("low")
        print(f"Entry candle low: {entry_candle_low}")
        day_open = retrieved_position.report_bag.get('day_open')
        print(f"Day open price: {day_open}")
        # 4. Update report bag
        # updated_bag = {"strategy": "momentum", "confidence": 0.90, "alerts_sent": 2}
        # await repo.update_report_bag("order_123456", updated_bag)
        # print(f"Updated report bag")
        #
        # # 5. Check for active positions for a symbol
        # has_active = await repo.has_active_position("AAPL")
        # print(f"Has active AAPL position: {has_active}")
        #
        # # 6. Get all active positions
        # active_positions = await repo.get_active_positions()
        # print(f"Total active positions: {len(active_positions)}")
        #
        # # 7. Get active positions for specific symbol
        # aapl_positions = await repo.get_active_positions("AAPL")
        # print(f"Active AAPL positions: {len(aapl_positions)}")
        #
        # # 8. Close a position
        # closed = await repo.close_position(
        #     request_id="order_123456",
        #     exit_price=155.75,
        #     exit_reason=ExitReason.TARGET,
        #     pnl=575.00  # (155.75 - 150.25) * 100 shares + fees
        # )
        # print(f"Position closed: {closed}")
        #
        # # 9. Get position statistics
        # stats = await repo.get_position_statistics()
        # print(f"Trading statistics: {stats}")
        #
        # # 10. Get position statistics for specific symbol
        # aapl_stats = await repo.get_position_statistics("AAPL")
        # print(f"AAPL statistics: {aapl_stats}")

        # 11. Health check
        health = await repo.health_check()
        print(f"Database health: {health}")

    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Always close the connection pool
        await repo.close()


# Example for trading bot integration
async def trading_bot_example():
    """Example showing how to integrate with a trading bot"""
    repo = TradePositionRepository(logging.getLogger("trading_bot"))

    try:
        await repo.initialize()

        # Before placing a new order, check if we already have an active position
        symbol = "TSLA"
        if await repo.has_active_position(symbol):
            print(f"Already have active position for {symbol}, skipping...")
            return

        # Create new position when order is executed
        new_position = TradePosition(
            id=None,
            symbol=symbol,
            entry_price=220.50,
            quantity=50,
            direction=TradeDirection.LONG,
            entry_time=datetime.now(),
            request_id=f"bot_order_{datetime.now().timestamp()}",
            stop_loss=215.00,
            target=230.00,
            is_active=True,
            initial_stop_loss=212.00,  # Original stop loss before any modifications
            report_bag={
                "bot_version": "2.1.0",
                "signal_strength": 0.78,
                "entry_type": "breakout",
                "risk_management": "atr_based",
                "position_size_percent": 2.5
            }
        )

        position_id = await repo.add_position(new_position)
        print(f"New {symbol} position created with ID: {position_id}")

        # Simulate monitoring and updating report bag with trade progress
        await asyncio.sleep(1)  # Simulate some time passing

        # Update report bag with monitoring data
        monitoring_data = {
            "bot_version": "2.1.0",
            "signal_strength": 0.78,
            "entry_type": "breakout",
            "risk_management": "atr_based",
            "position_size_percent": 2.5,
            "highest_price": 225.80,
            "trailing_stop_activated": True,
            "monitoring_alerts": 3
        }
        await repo.update_report_bag(new_position.request_id, monitoring_data)

        # Close position when target is hit
        await repo.close_position(
            request_id=new_position.request_id,
            exit_price=230.25,
            exit_reason=ExitReason.TARGET,
            pnl=487.50  # (230.25 - 220.50) * 50 shares
        )
        print(f"Position closed with profit")

    finally:
        await repo.close()


# Example with error handling
async def robust_example():
    """Example with proper error handling"""
    repo = TradePositionRepository()

    try:
        await repo.initialize()

        # Create position with comprehensive data
        test_position = TradePosition(
            id=None,
            symbol="NVDA",
            entry_price=450.75,
            quantity=25,
            direction=TradeDirection.LONG,
            entry_time=datetime.now(),
            request_id="robust_test_001",
            stop_loss=440.00,
            target=470.00,
            is_active=True,
            initial_stop_loss=435.00,  # Wider initial stop
            report_bag={
                "test_mode": True,
                "error_handling": "enabled",
                "validation_level": "strict",
                "retry_count": 0
            }
        )

        # Test adding position
        try:
            position_id = await repo.add_position(test_position)
            print(f"Successfully added position with ID: {position_id}")
        except InvalidPositionDataError as e:
            print(f"Position validation error: {e}")
            return
        except TradePositionRepositoryError as e:
            print(f"Repository error: {e}")
            return

        # Try to add duplicate position (should fail)
        try:
            duplicate_position = TradePosition(
                id=None,
                symbol="NVDA",
                entry_price=455.00,
                quantity=30,
                direction=TradeDirection.SHORT,
                entry_time=datetime.now(),
                request_id="robust_test_001",  # Same request_id - should fail
                stop_loss=460.00,
                target=445.00,
                is_active=True,
                initial_stop_loss=465.00,
                report_bag={"duplicate_test": True}
            )
            await repo.add_position(duplicate_position)
            print("ERROR: Duplicate position should have failed!")
        except TradePositionRepositoryError as e:
            print(f"Expected error for duplicate: {e}")

        # Test updating report bag with error handling
        try:
            error_report = {
                "test_mode": True,
                "error_handling": "enabled",
                "validation_level": "strict",
                "retry_count": 1,
                "last_error": "none",
                "status": "monitoring"
            }
            success = await repo.update_report_bag("robust_test_001", error_report)
            print(f"Report bag update successful: {success}")
        except Exception as e:
            print(f"Report bag update failed: {e}")

        # Test position retrieval with error handling
        try:
            position = await repo.get_position_by_request_id("robust_test_001")
            if position:
                print(f"Retrieved position: {position.symbol}")
                print(f"Initial stop loss: ${position.initial_stop_loss}")
                print(f"Current stop loss: ${position.stop_loss}")
                print(f"Report bag keys: {list(position.report_bag.keys())}")
            else:
                print("Position not found")
        except Exception as e:
            print(f"Error retrieving position: {e}")

        # Test invalid data scenarios
        try:
            invalid_position = TradePosition(
                id=None,
                symbol="",  # Invalid empty symbol
                entry_price=-100.0,  # Invalid negative price
                quantity=0,  # Invalid zero quantity
                direction=TradeDirection.LONG,
                entry_time=datetime.now(),
                request_id="invalid_test",
                initial_stop_loss=-50.0,  # Invalid negative initial stop
                report_bag={"invalid_test": True}
            )
            await repo.add_position(invalid_position)
        except InvalidPositionDataError as e:
            print(f"Expected validation error: {e}")

        # Clean up - close the test position
        try:
            await repo.close_position(
                request_id="robust_test_001",
                exit_price=465.25,
                exit_reason=ExitReason.TARGET,
                pnl=362.50
            )
            print("Test position closed successfully")
        except Exception as e:
            print(f"Error closing position: {e}")

    except DatabaseConnectionError as e:
        print(f"Database connection failed: {e}")
    except Exception as e:
        print(f"Unexpected error: {e}")
    finally:
        await repo.close()

# Run the examples
if __name__ == "__main__":
    print("=== Basic Usage Example ===")
    asyncio.run(example_usage())

    # print("\n=== Trading Bot Integration Example ===")
    # asyncio.run(trading_bot_example())
    #
    # print("\n=== Robust Error Handling Example ===")
    # asyncio.run(robust_example())
