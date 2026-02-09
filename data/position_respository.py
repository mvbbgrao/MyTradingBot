import json
import logging
import asyncpg
from contextlib import asynccontextmanager
from datetime import datetime
from typing import List, Optional, Dict, Any
from config.settings import (
    LAST_TRADING_DAY
)
import numpy as np

from data.models import TradePosition, TradeSide, ExitReason, PositionPhase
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

    Supports state machine phase tracking with MFE/MAE persistence.
    """

    def __init__(self, logger: Optional[logging.Logger] = None):
        """
        Initialize the repository with PostgreSQL connection string and optional logger.

        Args:
            logger: Optional logger instance. If None, creates a default logger.

        Raises:
            DatabaseConnectionError: If database setup fails
        """
        self.connection_string = DB_CONNECTION_STR or "postgresql://postgres:admin@localhost:5432/market_data"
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
                min_size=15,
                max_size=40,
                command_timeout=30
            )
            await self._setup_database()
            self.logger.info("TradePositionRepository initialized with PostgreSQL")
            self.logger.info(f"LAST TRADING DAY IN SETTINGS --- {LAST_TRADING_DAY} ")
        except Exception as e:
            self.logger.error(f"Failed to initialize repository: {e}")
            raise DatabaseConnectionError(f"Database initialization failed: {e}") from e

    async def close(self):
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()

    @asynccontextmanager
    async def _get_connection(self):
        if not self._pool:
            raise DatabaseConnectionError("Repository not initialized. Call initialize() first.")

        if self._pool._closed:
            self.logger.error("Pool is closed!")
            raise DatabaseConnectionError("Connection pool has been closed")

        conn = None
        try:
            conn = await self._pool.acquire()
            yield conn
        except Exception as e:
            self.logger.error(f"Database connection error: {type(e).__name__}: {repr(e)}")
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

            # Create position_phase enum type for state machine
            await conn.execute('''
                DO $$ BEGIN
                    CREATE TYPE position_phase AS ENUM ('prove', 'protect', 'trail', 'exited');
                EXCEPTION
                    WHEN duplicate_object THEN null;
                END $$;
            ''')

            await conn.execute('''
                               CREATE TABLE IF NOT EXISTS trade_positions
                               (
                                   id
                                   INT
                                   GENERATED
                                   ALWAYS AS
                                   IDENTITY
                                   PRIMARY
                                   KEY,
                                   symbol
                                   VARCHAR
                               (
                                   20
                               ) NOT NULL,
                                   entry_price DECIMAL
                               (
                                   10,
                                   4
                               ) NOT NULL CHECK
                               (
                                   entry_price >
                                   0
                               ),
                                   quantity INTEGER NOT NULL CHECK
                               (
                                   quantity >
                                   0
                               ),
                                   direction trade_direction NOT NULL,
                                   entry_time TIMESTAMP WITH TIME ZONE NOT NULL,
                                                            request_id VARCHAR (255) NOT NULL UNIQUE,
                                   stop_loss DECIMAL
                               (
                                   10,
                                   4
                               ) CHECK
                               (
                                   stop_loss >
                                   0
                               ),
                                   target DECIMAL
                               (
                                   10,
                                   4
                               ) CHECK
                               (
                                   target >
                                   0
                               ),
                                   is_active BOOLEAN NOT NULL DEFAULT TRUE,
                                   exit_price DECIMAL
                               (
                                   10,
                                   4
                               ) CHECK
                               (
                                   exit_price >
                                   0
                               ),
                                   exit_time TIMESTAMP
                                                        WITH TIME ZONE,
                                                            exit_reason exit_reason,
                                                            pnl DECIMAL (10, 4),
                                   created_at TIMESTAMP WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
                                   updated_at TIMESTAMP
                                                        WITH TIME ZONE NOT NULL DEFAULT CURRENT_TIMESTAMP,
                                                            initial_stop_loss DECIMAL (10, 4) CHECK
                               (
                                   initial_stop_loss >
                                   0
                               ),
                                   initial_risk_per_share DECIMAL
                               (
                                   10,
                                   4
                               ),
                                   partial_taken_r1_2 BOOLEAN NOT NULL DEFAULT FALSE,
                                   moved_to_breakeven BOOLEAN NOT NULL DEFAULT FALSE,
                                   last_trail_update_ts TIMESTAMP
                                                        WITH TIME ZONE,
                                                            report_bag JSONB,
                                                            actual_stop_loss DECIMAL (10, 4),
                                   initial_quantity INTEGER,
                                   CONSTRAINT check_exit_data CHECK
                               (
                               (
                                   is_active =
                                   FALSE
                                   AND
                                   exit_price
                                   IS
                                   NOT
                                   NULL
                                   AND
                                   exit_time
                                   IS
                                   NOT
                                   NULL
                               )
                                   OR is_active = TRUE
                                   )
                                   )
                               ''')

            # Add columns that may not exist (including new state machine columns)
            alter_statements = [
                # Existing columns
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS initial_stop_loss DECIMAL(10,4) CHECK(initial_stop_loss > 0)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS report_bag JSONB",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS initial_risk_per_share DECIMAL(10,4)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS partial_taken_r1_2 BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS moved_to_breakeven BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS last_trail_update_ts TIMESTAMP WITH TIME ZONE",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS actual_stop_loss DECIMAL(10,4)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS initial_quantity INTEGER",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS use_ghost_url BOOLEAN NOT NULL DEFAULT FALSE",

                # NEW: State machine phase tracking columns
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS phase VARCHAR(20) DEFAULT 'prove'",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS mfe_r DECIMAL(10,4)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS mae_r DECIMAL(10,4)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS peak_r DECIMAL(10,4)",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS partial_taken BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS locked_2r BOOLEAN NOT NULL DEFAULT FALSE",
                "ALTER TABLE trade_positions ADD COLUMN IF NOT EXISTS locked_3r BOOLEAN NOT NULL DEFAULT FALSE",
            ]

            for alter_sql in alter_statements:
                try:
                    await conn.execute(alter_sql)
                except Exception as e:
                    self.logger.debug(f"Column may already exist: {e}")

            # Create indexes
            indexes = [
                "CREATE INDEX IF NOT EXISTS idx_symbol ON trade_positions(symbol)",
                "CREATE INDEX IF NOT EXISTS idx_request_id ON trade_positions(request_id)",
                "CREATE INDEX IF NOT EXISTS idx_is_active ON trade_positions(is_active)",
                "CREATE INDEX IF NOT EXISTS idx_entry_time ON trade_positions(entry_time)",
                "CREATE INDEX IF NOT EXISTS idx_symbol_active ON trade_positions(symbol, is_active)",
                "CREATE INDEX IF NOT EXISTS idx_report_bag ON trade_positions USING GIN(report_bag)",
                # NEW: Index for phase queries
                "CREATE INDEX IF NOT EXISTS idx_phase ON trade_positions(phase)",
                "CREATE INDEX IF NOT EXISTS idx_active_phase ON trade_positions(is_active, phase)",
            ]

            for index_sql in indexes:
                await conn.execute(index_sql)

            await conn.execute('''
                               CREATE
                               OR REPLACE FUNCTION update_updated_at_column()
                RETURNS TRIGGER AS $$
                               BEGIN
                    NEW.updated_at
                               = CURRENT_TIMESTAMP;
                               RETURN NEW;
                               END;
                $$
                               language 'plpgsql';
                               ''')

            await conn.execute('''
                DO $$
                BEGIN
                    CREATE TRIGGER update_trade_positions_updated_at
                    AFTER UPDATE ON trade_positions
                    FOR EACH ROW
                    EXECUTE PROCEDURE update_updated_at_column();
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
            direction=TradeSide(row['direction']),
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
            initial_risk_per_share=float(row['initial_risk_per_share']) if row.get(
                'initial_risk_per_share') is not None else None,
            partial_taken_r1_2=bool(row.get('partial_taken_r1_2', False)),
            moved_to_breakeven=bool(row.get('moved_to_breakeven', False)),
            last_trail_update_ts=row.get('last_trail_update_ts'),
            actual_stop_loss=float(row['actual_stop_loss']) if row.get('actual_stop_loss') is not None else None,
            initial_quantity=row.get('initial_quantity'),
            use_ghost_url=bool(row.get('use_ghost_url', False)),
            # NEW: State machine fields
            phase=row.get('phase', 'prove') or 'prove',
            mfe_r=float(row['mfe_r']) if row.get('mfe_r') is not None else None,
            mae_r=float(row['mae_r']) if row.get('mae_r') is not None else None,
            peak_r=float(row['peak_r']) if row.get('peak_r') is not None else None,
            partial_taken=bool(row.get('partial_taken', False)),
            locked_2r=bool(row.get('locked_2r', False)),
            locked_3r=bool(row.get('locked_3r', False)),
        )
        pos.initial_risk_amount = pos.initial_risk_per_share * pos.quantity if pos.initial_risk_per_share else None
        if pos.initial_quantity is None or pos.initial_quantity <= 0:
            pos.initial_quantity = pos.quantity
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
                return [clean_value(v) for v in value]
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
            cleaned_report_bag = self.clean_report_bag(position.report_bag)
            async with self._get_connection() as conn:
                result = await conn.fetchrow('''
                                             INSERT INTO trade_positions (symbol, entry_price, quantity, direction,
                                                                          entry_time, request_id,
                                                                          stop_loss, target, is_active, exit_price,
                                                                          exit_time, exit_reason, pnl,
                                                                          initial_stop_loss, initial_risk_per_share,
                                                                          partial_taken_r1_2, moved_to_breakeven,
                                                                          last_trail_update_ts, report_bag,
                                                                          actual_stop_loss, initial_quantity,
                                                                          use_ghost_url,
                                                                          phase, mfe_r, mae_r, peak_r,
                                                                          partial_taken, locked_2r, locked_3r)
                                             VALUES ($1, $2, $3, $4, $5, $6,
                                                     $7, $8, $9, $10, $11, $12, $13,
                                                     $14, $15, $16, $17, $18, $19,
                                                     $20, $21, $22,
                                                     $23, $24, $25, $26,
                                                     $27, $28, $29) RETURNING id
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
                                             position.initial_risk_per_share,
                                             position.partial_taken_r1_2,
                                             position.moved_to_breakeven,
                                             position.last_trail_update_ts,
                                             json.dumps(cleaned_report_bag),
                                             position.actual_stop_loss,
                                             position.initial_quantity,
                                             position.use_ghost_url,
                                             # NEW: State machine fields
                                             position.phase,
                                             position.mfe_r,
                                             position.mae_r,
                                             position.peak_r,
                                             position.partial_taken,
                                             position.locked_2r,
                                             position.locked_3r,
                                             )
                position_id = result['id']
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
        try:
            self._validate_position(position)
            cleaned_report_bag = self.clean_report_bag(position.report_bag)
            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET symbol                 = $1,
                                                entry_price            = $2,
                                                quantity               = $3,
                                                direction              = $4,
                                                entry_time             = $5,
                                                request_id             = $6,
                                                stop_loss              = $7,
                                                target                 = $8,
                                                is_active              = $9,
                                                exit_price             = $10,
                                                exit_time              = $11,
                                                exit_reason            = $12,
                                                pnl                    = $13,
                                                initial_stop_loss      = $14,
                                                initial_risk_per_share = $15,
                                                partial_taken_r1_2     = $16,
                                                moved_to_breakeven     = $17,
                                                last_trail_update_ts   = $18,
                                                report_bag             = $19,
                                                actual_stop_loss       = $20,
                                                initial_quantity       = $21,
                                                use_ghost_url          = $22,
                                                phase                  = $23,
                                                mfe_r                  = $24,
                                                mae_r                  = $25,
                                                peak_r                 = $26,
                                                partial_taken          = $27,
                                                locked_2r              = $28,
                                                locked_3r              = $29
                                            WHERE id = $30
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
                                            position.initial_risk_per_share,
                                            position.partial_taken_r1_2,
                                            position.moved_to_breakeven,
                                            position.last_trail_update_ts,
                                            json.dumps(cleaned_report_bag),
                                            position.actual_stop_loss,
                                            position.initial_quantity,
                                            position.use_ghost_url,
                                            # NEW: State machine fields
                                            position.phase,
                                            position.mfe_r,
                                            position.mae_r,
                                            position.peak_r,
                                            position.partial_taken,
                                            position.locked_2r,
                                            position.locked_3r,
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
        try:
            self._validate_position(position)
            cleaned_report_bag = self.clean_report_bag(position.report_bag)
            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET symbol                 = $1,
                                                entry_price            = $2,
                                                quantity               = $3,
                                                direction              = $4,
                                                entry_time             = $5,
                                                stop_loss              = $6,
                                                target                 = $7,
                                                is_active              = $8,
                                                exit_price             = $9,
                                                exit_time              = $10,
                                                exit_reason            = $11,
                                                pnl                    = $12,
                                                initial_stop_loss      = $13,
                                                initial_risk_per_share = $14,
                                                partial_taken_r1_2     = $15,
                                                moved_to_breakeven     = $16,
                                                last_trail_update_ts   = $17,
                                                report_bag             = $18,
                                                actual_stop_loss       = $19,
                                                initial_quantity       = $20,
                                                use_ghost_url          = $21,
                                                phase                  = $22,
                                                mfe_r                  = $23,
                                                mae_r                  = $24,
                                                peak_r                 = $25,
                                                partial_taken          = $26,
                                                locked_2r              = $27,
                                                locked_3r              = $28
                                            WHERE request_id = $29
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
                                            position.initial_risk_per_share,
                                            position.partial_taken_r1_2,
                                            position.moved_to_breakeven,
                                            position.last_trail_update_ts,
                                            json.dumps(cleaned_report_bag),
                                            position.actual_stop_loss,
                                            position.initial_quantity,
                                            position.use_ghost_url,
                                            # NEW: State machine fields
                                            position.phase,
                                            position.mfe_r,
                                            position.mae_r,
                                            position.peak_r,
                                            position.partial_taken,
                                            position.locked_2r,
                                            position.locked_3r,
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

    async def close_position_by_id(self, position_id: int, exit_price: float, exit_reason: ExitReason,
                                   pnl: float) -> bool:
        try:
            if exit_price <= 0:
                raise InvalidPositionDataError("Exit price must be positive")
            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET is_active   = FALSE,
                                                exit_price  = $1,
                                                exit_time   = $2,
                                                exit_reason = $3,
                                                pnl         = $4,
                                                phase       = $5
                                            WHERE id = $6
                                              AND is_active = TRUE
                                            ''',
                                            exit_price,
                                            datetime.now(),
                                            exit_reason.value,
                                            pnl,
                                            PositionPhase.EXITED.value,  # Set phase to EXITED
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
        try:
            if exit_price <= 0:
                raise InvalidPositionDataError("Exit price must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET is_active   = FALSE,
                                                exit_price  = $1,
                                                exit_time   = $2,
                                                exit_reason = $3,
                                                pnl         = $4,
                                                phase       = $5
                                            WHERE request_id = $6
                                              AND is_active = TRUE
                                            ''',
                                            exit_price,
                                            datetime.now(),
                                            exit_reason.value,
                                            pnl,
                                            PositionPhase.EXITED.value,  # Set phase to EXITED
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

    async def update_position_stop_loss(self, request_id: str, stop_loss: float, move_to_be: bool = False) -> bool:
        """
        Update the stop loss price for a position.

        Args:
            request_id: The request ID of the position to update
            stop_loss: New stop loss price
            move_to_be: Whether this update is a move to breakeven

        Returns:
            bool: True if update was successful, False otherwise
        """
        try:
            if stop_loss <= 0:
                raise InvalidPositionDataError("Stop loss must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET stop_loss            = $1,
                                                moved_to_breakeven   = $2,
                                                last_trail_update_ts = $3
                                            WHERE request_id = $4
                                            ''', stop_loss, move_to_be, datetime.now(), request_id)
                updated = result == "UPDATE 1"
                if updated:
                    self.logger.info(f"Updated stop loss for position {request_id}")
                else:
                    self.logger.warning(f"No position found with request_id: {request_id}")
                return updated
        except Exception as e:
            self.logger.error(f"Failed to update stop loss for {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update stop loss: {e}") from e

    # =========================================================================
    # NEW: State machine specific update methods
    # =========================================================================

    async def update_position_phase(
            self,
            request_id: str,
            phase: str,
            stop_loss: Optional[float] = None,
            mfe_r: Optional[float] = None,
            mae_r: Optional[float] = None,
            peak_r: Optional[float] = None,
    ) -> bool:
        """
        Update position phase and related state machine fields.

        This is the primary method for persisting state machine transitions.

        Args:
            request_id: The request ID of the position
            phase: New phase value ('prove', 'protect', 'trail', 'exited')
            stop_loss: Optional new stop loss
            mfe_r: Optional MFE in R-multiples
            mae_r: Optional MAE in R-multiples
            peak_r: Optional peak R achieved

        Returns:
            bool: True if update was successful
        """
        try:
            async with self._get_connection() as conn:
                # Build dynamic update
                updates = ["phase = $1", "last_trail_update_ts = $2"]
                params = [phase, datetime.now()]
                param_idx = 3

                if stop_loss is not None:
                    updates.append(f"stop_loss = ${param_idx}")
                    params.append(stop_loss)
                    param_idx += 1

                if mfe_r is not None:
                    updates.append(f"mfe_r = ${param_idx}")
                    params.append(mfe_r)
                    param_idx += 1

                if mae_r is not None:
                    updates.append(f"mae_r = ${param_idx}")
                    params.append(mae_r)
                    param_idx += 1

                if peak_r is not None:
                    updates.append(f"peak_r = ${param_idx}")
                    params.append(peak_r)
                    param_idx += 1

                params.append(request_id)

                query = f'''
                    UPDATE trade_positions 
                    SET {", ".join(updates)}
                    WHERE request_id = ${param_idx}
                '''

                result = await conn.execute(query, *params)
                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated phase to '{phase}' for position {request_id}")
                else:
                    self.logger.warning(f"No position found with request_id: {request_id}")

                return updated

        except Exception as e:
            self.logger.error(f"Failed to update phase for {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update phase: {e}") from e

    async def update_position_mfe_mae(
            self,
            request_id: str,
            mfe_r: float,
            mae_r: float,
            peak_r: float,
    ) -> bool:
        """
        Update MFE/MAE/Peak R tracking for a position.

        Called periodically to persist R-multiple tracking.

        Args:
            request_id: The request ID of the position
            mfe_r: Maximum Favorable Excursion in R
            mae_r: Maximum Adverse Excursion in R
            peak_r: Peak R achieved

        Returns:
            bool: True if update was successful
        """
        try:
            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET mfe_r                = $1,
                                                mae_r                = $2,
                                                peak_r               = $3,
                                                last_trail_update_ts = $4
                                            WHERE request_id = $5
                                            ''', mfe_r, mae_r, peak_r, datetime.now(), request_id)

                updated = result == "UPDATE 1"
                return updated

        except Exception as e:
            self.logger.error(f"Failed to update MFE/MAE for {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update MFE/MAE: {e}") from e

    async def update_position_partial_flags(
            self,
            request_id: str,
            partial_taken: Optional[bool] = None,
            locked_2r: Optional[bool] = None,
            locked_3r: Optional[bool] = None,
            new_quantity: Optional[int] = None,
            new_stop_loss: Optional[float] = None,
    ) -> bool:
        """
        Update partial exit flags and quantity after taking profits.

        Args:
            request_id: The request ID of the position
            partial_taken: Whether generic partial was taken
            locked_2r: Whether 2R lock was triggered
            locked_3r: Whether 3R lock was triggered
            new_quantity: Updated quantity after partial
            new_stop_loss: Updated stop loss after partial

        Returns:
            bool: True if update was successful
        """
        try:
            async with self._get_connection() as conn:
                updates = ["last_trail_update_ts = $1"]
                params = [datetime.now()]
                param_idx = 2

                if partial_taken is not None:
                    updates.append(f"partial_taken = ${param_idx}")
                    params.append(partial_taken)
                    param_idx += 1

                if locked_2r is not None:
                    updates.append(f"locked_2r = ${param_idx}")
                    params.append(locked_2r)
                    param_idx += 1

                if locked_3r is not None:
                    updates.append(f"locked_3r = ${param_idx}")
                    params.append(locked_3r)
                    param_idx += 1

                if new_quantity is not None:
                    updates.append(f"quantity = ${param_idx}")
                    params.append(new_quantity)
                    param_idx += 1

                if new_stop_loss is not None:
                    updates.append(f"stop_loss = ${param_idx}")
                    params.append(new_stop_loss)
                    param_idx += 1

                params.append(request_id)

                query = f'''
                    UPDATE trade_positions 
                    SET {", ".join(updates)}
                    WHERE request_id = ${param_idx}
                '''

                result = await conn.execute(query, *params)
                updated = result == "UPDATE 1"

                if updated:
                    self.logger.info(f"Updated partial flags for position {request_id}")

                return updated

        except Exception as e:
            self.logger.error(f"Failed to update partial flags for {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update partial flags: {e}") from e

    async def get_positions_by_phase(self, phase: str, active_only: bool = True) -> List[TradePosition]:
        """
        Get positions filtered by phase.

        Args:
            phase: Phase to filter by ('prove', 'protect', 'trail', 'exited')
            active_only: If True, only return active positions

        Returns:
            List of TradePosition objects
        """
        try:
            async with self._get_connection() as conn:
                if active_only:
                    rows = await conn.fetch('''
                                            SELECT *
                                            FROM trade_positions
                                            WHERE phase = $1
                                              AND is_active = TRUE
                                            ORDER BY entry_time DESC
                                            ''', phase)
                else:
                    rows = await conn.fetch('''
                                            SELECT *
                                            FROM trade_positions
                                            WHERE phase = $1
                                            ORDER BY entry_time DESC
                                            ''', phase)

                return [self._row_to_position(row) for row in rows]

        except Exception as e:
            self.logger.error(f"Failed to get positions by phase {phase}: {e}")
            raise TradePositionRepositoryError(f"Failed to get positions by phase: {e}") from e

    async def get_phase_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about positions by phase.

        Returns aggregated data for monitoring the state machine performance.
        """
        try:
            async with self._get_connection() as conn:
                rows = await conn.fetch('''
                                        SELECT phase,
                                               COUNT(*) as count,
                        COUNT(*) FILTER (WHERE is_active = TRUE) as active_count,
                        AVG(mfe_r) as avg_mfe_r,
                        AVG(mae_r) as avg_mae_r,
                        AVG(peak_r) as avg_peak_r,
                        AVG(pnl) FILTER (WHERE is_active = FALSE) as avg_pnl
                                        FROM trade_positions
                                        GROUP BY phase
                                        ''')

                stats = {}
                for row in rows:
                    phase = row['phase'] or 'unknown'
                    stats[phase] = {
                        'total': row['count'],
                        'active': row['active_count'],
                        'avg_mfe_r': float(row['avg_mfe_r']) if row['avg_mfe_r'] else None,
                        'avg_mae_r': float(row['avg_mae_r']) if row['avg_mae_r'] else None,
                        'avg_peak_r': float(row['avg_peak_r']) if row['avg_peak_r'] else None,
                        'avg_pnl': float(row['avg_pnl']) if row['avg_pnl'] else None,
                    }

                return stats

        except Exception as e:
            self.logger.error(f"Failed to get phase statistics: {e}")
            raise TradePositionRepositoryError(f"Failed to get phase statistics: {e}") from e

    # =========================================================================
    # Existing methods (unchanged from original)
    # =========================================================================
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
                                             SELECT 1
                                             FROM trade_positions
                                             WHERE symbol = $1
                                               AND is_active = TRUE LIMIT 1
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
                                            UPDATE trade_positions
                                            SET report_bag = $1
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
    async def reduce_position_quantity(self, request_id, qty, stop_loss: float, partial_taken_r1_2):
        try:
            if qty < 0:
                raise InvalidPositionDataError("Quantity must be positive")
            if stop_loss <= 0:
                raise InvalidPositionDataError("Stop loss must be positive")

            async with self._get_connection() as conn:
                result = await conn.execute('''
                                            UPDATE trade_positions
                                            SET quantity             = $1,
                                                partial_taken_r1_2   = $2,
                                                stop_loss            = $3,
                                                last_trail_update_ts = $4
                                            WHERE request_id = $5
                                            ''', qty, partial_taken_r1_2, stop_loss, datetime.now(), request_id)
                updated = result == "UPDATE 1"
                if updated:
                    self.logger.info(f"Updated quantity for position {request_id}")
                else:
                    self.logger.warning(f"No position found with request_id: {request_id}")
                return updated
        except Exception as e:
            self.logger.error(f"Failed to update quantity for position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to update stop loss: {e}") from e

    async def get_active_positions(self, symbol: Optional[str] = None) -> List[TradePosition]:
        """Get all active positions, optionally filtered by symbol."""
        try:
            async with self._get_connection() as conn:
                if symbol:
                    rows = await conn.fetch('''
                                            SELECT *
                                            FROM trade_positions
                                            WHERE is_active = TRUE
                                              AND symbol = $1
                                            ORDER BY entry_time DESC
                                            ''', symbol.upper().strip())
                else:
                    rows = await conn.fetch('''
                                            SELECT *
                                            FROM trade_positions
                                            WHERE is_active = TRUE
                                            ORDER BY entry_time DESC
                                            ''')
                return [self._row_to_position(row) for row in rows]
        except Exception as e:
            self.logger.error(f"Failed to get active positions: {e}")
            raise TradePositionRepositoryError(f"Failed to get active positions: {e}") from e

    async def get_all_positions(self) -> List[TradePosition]:
        """Get all positions."""
        try:
            async with self._get_connection() as conn:
                rows = await conn.fetch('''
                                        SELECT *
                                        FROM trade_positions
                                        ORDER BY entry_time DESC
                                        ''')
                return [self._row_to_position(row) for row in rows]
        except Exception as e:
            self.logger.error(f"Failed to get all positions: {e}")
            raise TradePositionRepositoryError(f"Failed to get all positions: {e}") from e

    async def get_position_by_request_id(self, request_id: str) -> Optional[TradePosition]:
        """Get a position by its request ID."""
        try:
            async with self._get_connection() as conn:
                row = await conn.fetchrow('''
                                          SELECT *
                                          FROM trade_positions
                                          WHERE request_id = $1
                                          ''', request_id)
                if row:
                    return self._row_to_position(row)
                return None
        except Exception as e:
            self.logger.error(f"Failed to get position {request_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to get position: {e}") from e

    async def get_position_by_id(self, position_id: int) -> Optional[TradePosition]:
        """Get a position by its database ID."""
        try:
            async with self._get_connection() as conn:
                row = await conn.fetchrow('''
                                          SELECT *
                                          FROM trade_positions
                                          WHERE id = $1
                                          ''', position_id)
                if row:
                    return self._row_to_position(row)
                return None
        except Exception as e:
            self.logger.error(f"Failed to get position {position_id}: {e}")
            raise TradePositionRepositoryError(f"Failed to get position: {e}") from e

    async def get_position_statistics(self, symbol: Optional[str] = None) -> dict:
        """Get trading statistics."""
        try:
            async with self._get_connection() as conn:
                base_query = '''
                             SELECT COUNT(*)                                                       as total_trades, \
                                    SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END)             as closed_trades, \
                                    SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades, \
                                    SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades, \
                                    SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END)           as total_pnl, \
                                    AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as avg_pnl, \
                                    MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as max_profit, \
                                    MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as max_loss
                             FROM trade_positions \
                             '''
                if symbol:
                    row = await conn.fetchrow(base_query + ' WHERE symbol = $1', symbol.upper().strip())
                else:
                    row = await conn.fetchrow(base_query)
                stats = {
                    'total_trades': row['total_trades'] or 0,
                    'closed_trades': row['closed_trades'] or 0,
                    'active_trades': (row['total_trades'] or 0) - (row['closed_trades'] or 0),
                    'winning_trades': row['winning_trades'] or 0,
                    'losing_trades': row['losing_trades'] or 0,
                    'total_pnl': row['total_pnl'] or 0.0,
                    'avg_pnl': row['avg_pnl'] or 0.0,
                    'max_profit': row['max_profit'] or 0.0,
                    'max_loss': row['max_loss'] or 0.0,
                    'win_rate': (row['winning_trades'] or 0) / max(row['closed_trades'] or 1, 1) * 100
                }
                return stats
        except Exception as e:
            self.logger.error(f"Failed to get statistics: {e}")
            raise TradePositionRepositoryError(f"Failed to get statistics: {e}") from e

    async def get_today_position_statistics(self, symbol: Optional[str] = None) -> dict:
        try:
            async with self._get_connection() as conn:
                base_query = '''
                             SELECT COUNT(*)                                                       as total_trades, \
                                    SUM(CASE WHEN is_active = FALSE THEN 1 ELSE 0 END)             as closed_trades, \
                                    SUM(CASE WHEN is_active = FALSE AND pnl > 0 THEN 1 ELSE 0 END) as winning_trades, \
                                    SUM(CASE WHEN is_active = FALSE AND pnl < 0 THEN 1 ELSE 0 END) as losing_trades, \
                                    SUM(CASE WHEN is_active = FALSE THEN pnl ELSE 0 END)           as total_pnl, \
                                    AVG(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as avg_pnl, \
                                    MAX(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as max_profit, \
                                    MIN(CASE WHEN is_active = FALSE THEN pnl ELSE NULL END)        as max_loss
                             FROM trade_positions
                             WHERE entry_time >= date_trunc('day', CURRENT_DATE) \
                             '''
                if symbol:
                    row = await conn.fetchrow(base_query + ' AND symbol = $1', symbol.upper().strip())
                else:
                    row = await conn.fetchrow(base_query)
                stats = {
                    'total_trades': row['total_trades'] or 0,
                    'closed_trades': row['closed_trades'] or 0,
                    'active_trades': (row['total_trades'] or 0) - (row['closed_trades'] or 0),
                    'winning_trades': row['winning_trades'] or 0,
                    'losing_trades': row['losing_trades'] or 0,
                    'total_pnl': row['total_pnl'] or 0.0,
                    'avg_pnl': row['avg_pnl'] or 0.0,
                    'max_profit': row['max_profit'] or 0.0,
                    'max_loss': row['max_loss'] or 0.0,
                    'win_rate': (row['winning_trades'] or 0) / max(row['closed_trades'] or 1, 1) * 100
                }
                return stats
        except Exception as e:
            self.logger.error(f"Failed to get today's statistics: {e}")
            raise TradePositionRepositoryError(f"Failed to get today's statistics: {e}") from e

    async def delete_position_by_id(self, position_id: int) -> bool:
        """Delete a position by its database ID."""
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
        """Delete a position by request ID."""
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
        """Perform health check on the database."""
        try:
            async with self._get_connection() as conn:
                total_positions = await conn.fetchval("SELECT COUNT(*) FROM trade_positions")
                active_positions = await conn.fetchval("SELECT COUNT(*) FROM trade_positions WHERE is_active = TRUE")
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