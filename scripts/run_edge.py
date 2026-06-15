#!/usr/bin/env python3
"""Run the MODBUS-RTU edge control-loop demonstration.

Thin wrapper around ``gridmind edge`` showing the Raspberry-Pi edge layer:
sensors are published to a MODBUS holding-register map, the controller reads
them back over MODBUS, decides a diesel setpoint and writes it back.
"""

from __future__ import annotations

from gridmind.cli import main

if __name__ == "__main__":
    import sys

    main(["edge", *sys.argv[1:]])
