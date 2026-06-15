"""Tests for the MODBUS-RTU edge bridge (Computer Engineering proof)."""

from gridmind.edge.modbus_bridge import (
    REG_DIESEL_LEVEL,
    ModbusBridge,
    SensorSample,
    build_rtu_frame,
    check_rtu_frame,
    crc16_modbus,
    read_holding_request,
)


def test_crc16_modbus_known_vector():
    # Canonical CRC-16/MODBUS check value for ASCII "123456789".
    assert crc16_modbus(b"123456789") == 0x4B37


def test_rtu_frame_round_trip_and_corruption():
    frame = build_rtu_frame(slave=1, function=3, payload=b"\x00\x00\x00\x06")
    assert check_rtu_frame(frame)
    # flip a bit in the body -> CRC check must fail
    corrupt = bytearray(frame)
    corrupt[2] ^= 0x01
    assert not check_rtu_frame(bytes(corrupt))


def test_read_holding_request_encoding():
    frame = read_holding_request(slave=1, address=0, count=6)
    # addr(1) func(3) hi/lo addr (00 00) hi/lo count (00 06) + 2 CRC bytes
    assert frame[0] == 0x01 and frame[1] == 0x03
    assert frame[2:6] == b"\x00\x00\x00\x06"
    assert len(frame) == 8
    assert check_rtu_frame(frame)


def test_sensor_publish_read_round_trip():
    bridge = ModbusBridge()
    sample = SensorSample(
        pv_voltage=31.4, pv_current=7.9, pv_power=3500.0,
        soc=0.62, load_w=6200.0, irradiance=820.0,
    )
    bridge.publish_sensors(sample)
    out = bridge.read_sensors()
    assert abs(out["pv_voltage"] - 31.4) < 0.01
    assert abs(out["pv_current"] - 7.9) < 0.01
    assert abs(out["soc"] - 0.62) < 0.001
    assert out["pv_power"] == 3500.0
    assert out["irradiance"] == 820.0


def test_setpoint_write_read_round_trip_signed_battery():
    bridge = ModbusBridge()
    bridge.write_setpoints(diesel_level=3, diesel_power_w=12000.0, battery_cmd_kw=-4.5)
    sp = bridge.read_setpoints()
    assert sp["diesel_level"] == 3
    assert sp["diesel_power_w"] == 12000.0
    assert abs(sp["battery_cmd_kw"] - (-4.5)) < 0.01
    # the diesel level lives at its mapped register
    assert bridge._read(REG_DIESEL_LEVEL, 1)[0] == 3
