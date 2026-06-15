"""MODBUS-RTU edge bridge for the Raspberry-Pi field controller.

Computer / Embedded Engineering proof: this module models the real-time edge
layer that runs on the Raspberry Pi in the field.  Sensor telemetry (PV
voltage/current/power, battery SoC, load) and control setpoints (diesel level,
battery command) live in a MODBUS holding-register map; the bridge reads
sensors and writes setpoints over MODBUS, and constructs/validates wire-level
MODBUS-RTU frames with a hand-written CRC-16/MODBUS.

Everything here runs in-process against a simulated MODBUS slave (pymodbus
datastore) so it is fully testable on a laptop and in CI; on real hardware the
same register map is served over an RS-485 serial line.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from pymodbus.datastore import (
    ModbusSequentialDataBlock,
    ModbusServerContext,
    ModbusSlaveContext,
)

# --------------------------------------------------------------------------- #
# Holding-register map (16-bit unsigned registers)
# --------------------------------------------------------------------------- #
REG_PV_VOLTAGE = 0      # PV terminal voltage, scaled x100 (V)
REG_PV_CURRENT = 1      # PV current, scaled x100 (A)
REG_PV_POWER = 2        # PV power (W)
REG_BATT_SOC = 3        # battery state of charge, scaled x10000 (fraction)
REG_LOAD_POWER = 4      # load demand (W)
REG_IRRADIANCE = 5      # plane-of-array irradiance (W/m^2)
REG_DIESEL_LEVEL = 10   # commanded diesel setpoint level (0..N-1)
REG_DIESEL_POWER = 11   # commanded diesel power (W)
REG_BATT_CMD = 12       # battery power command, offset-encoded (see scale)

_BATT_CMD_OFFSET = 32768  # encode signed kW*100 into an unsigned register

# MODBUS function codes
FC_READ_HOLDING = 3
FC_WRITE_MULTIPLE = 16


# --------------------------------------------------------------------------- #
# CRC-16/MODBUS  (poly 0xA001, init 0xFFFF) -- canonical check value 0x4B37
# --------------------------------------------------------------------------- #
def crc16_modbus(data: bytes) -> int:
    """Compute the CRC-16/MODBUS of ``data`` (reflected, poly 0xA001)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            if crc & 0x0001:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc & 0xFFFF


def build_rtu_frame(slave: int, function: int, payload: bytes) -> bytes:
    """Build a MODBUS-RTU frame: addr, function, payload, CRC16 (little-endian)."""
    body = bytes([slave & 0xFF, function & 0xFF]) + payload
    crc = crc16_modbus(body)
    return body + bytes([crc & 0xFF, (crc >> 8) & 0xFF])


def check_rtu_frame(frame: bytes) -> bool:
    """Validate a MODBUS-RTU frame's trailing CRC."""
    if len(frame) < 4:
        return False
    body, crc_lo, crc_hi = frame[:-2], frame[-2], frame[-1]
    return crc16_modbus(body) == (crc_lo | (crc_hi << 8))


def read_holding_request(slave: int, address: int, count: int) -> bytes:
    """Encode a 'read holding registers' (FC 3) RTU request frame."""
    payload = bytes(
        [(address >> 8) & 0xFF, address & 0xFF, (count >> 8) & 0xFF, count & 0xFF]
    )
    return build_rtu_frame(slave, FC_READ_HOLDING, payload)


# --------------------------------------------------------------------------- #
# Simulated edge device + bridge
# --------------------------------------------------------------------------- #
@dataclass
class SensorSample:
    pv_voltage: float
    pv_current: float
    pv_power: float
    soc: float
    load_w: float
    irradiance: float


class ModbusBridge:
    """Reads sensors and writes setpoints over a (simulated) MODBUS link."""

    def __init__(self, slave_id: int = 1, n_registers: int = 64) -> None:
        self.slave_id = slave_id
        block = ModbusSequentialDataBlock(0, [0] * n_registers)
        self.slave = ModbusSlaveContext(hr=block)
        self.context = ModbusServerContext(slaves=self.slave, single=True)

    # -- low level register access ----------------------------------------- #
    def _write(self, address: int, values: List[int]) -> None:
        clamped = [max(0, min(0xFFFF, int(round(v)))) for v in values]
        self.slave.setValues(FC_WRITE_MULTIPLE, address, clamped)

    def _read(self, address: int, count: int) -> List[int]:
        return list(self.slave.getValues(FC_READ_HOLDING, address, count))

    # -- sensor telemetry --------------------------------------------------- #
    def publish_sensors(self, sample: SensorSample) -> None:
        """Write a sensor sample into the holding-register map (device side)."""
        self._write(REG_PV_VOLTAGE, [sample.pv_voltage * 100])
        self._write(REG_PV_CURRENT, [sample.pv_current * 100])
        self._write(REG_PV_POWER, [sample.pv_power])
        self._write(REG_BATT_SOC, [sample.soc * 10000])
        self._write(REG_LOAD_POWER, [sample.load_w])
        self._write(REG_IRRADIANCE, [sample.irradiance])

    def read_sensors(self) -> Dict[str, float]:
        """Read and rescale the sensor block (controller side)."""
        regs = self._read(REG_PV_VOLTAGE, 6)
        return {
            "pv_voltage": regs[0] / 100.0,
            "pv_current": regs[1] / 100.0,
            "pv_power": float(regs[2]),
            "soc": regs[3] / 10000.0,
            "load_w": float(regs[4]),
            "irradiance": float(regs[5]),
        }

    # -- control setpoints -------------------------------------------------- #
    def write_setpoints(self, diesel_level: int, diesel_power_w: float,
                        battery_cmd_kw: float = 0.0) -> None:
        """Dispatch control setpoints to the edge device registers."""
        self._write(REG_DIESEL_LEVEL, [diesel_level])
        self._write(REG_DIESEL_POWER, [diesel_power_w])
        encoded = _BATT_CMD_OFFSET + int(round(battery_cmd_kw * 100))
        self._write(REG_BATT_CMD, [encoded])

    def read_setpoints(self) -> Dict[str, float]:
        level = self._read(REG_DIESEL_LEVEL, 1)[0]
        power = self._read(REG_DIESEL_POWER, 1)[0]
        batt = self._read(REG_BATT_CMD, 1)[0]
        return {
            "diesel_level": int(level),
            "diesel_power_w": float(power),
            "battery_cmd_kw": (batt - _BATT_CMD_OFFSET) / 100.0,
        }
