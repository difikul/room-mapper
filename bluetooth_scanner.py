"""
Bluetooth Scanner Module
Skenuje okolní BLE (Bluetooth Low Energy) zařízení a jejich RSSI.
Používá knihovnu bleak pro cross-platform BLE sken.
"""

import asyncio
import platform
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class BleDevice:
    """Nalezené BLE zařízení."""
    name: str
    address: str  # MAC adresa
    rssi: int     # síla signálu v dBm
    distance_m: float = 0.0  # odhadovaná vzdálenost v metrech


def estimate_ble_distance(rssi: int, tx_power: int = -59) -> float:
    """
    Odhad vzdálenosti z BLE RSSI.
    tx_power: referenční RSSI na 1 metr (BLE typicky -59 dBm).
    Používá log-distance path loss model.
    """
    if rssi >= 0:
        return 0.0
    n = 2.0  # path loss exponent (BLE v interiéru ~2.0-3.0)
    distance = 10 ** ((tx_power - rssi) / (10 * n))
    return round(distance, 2)


async def ble_scan_async(timeout: float = 5.0) -> List[BleDevice]:
    """
    Asynchronní BLE sken.

    Args:
        timeout: doba skenování v sekundách

    Returns:
        seznam nalezených BLE zařízení
    """
    try:
        from bleak import BleakScanner
    except ImportError:
        print("[BLE] VAROVANI: bleak neni nainstalovan (pip install bleak)")
        return []

    devices = []

    try:
        print(f"[BLE] Skenuji BLE zarizeni ({timeout}s)...")
        discovered = await BleakScanner.discover(timeout=timeout)

        for d in discovered:
            rssi = d.rssi if d.rssi else -100
            name = d.name or "(neznámé)"
            distance = estimate_ble_distance(rssi)

            devices.append(BleDevice(
                name=name,
                address=d.address,
                rssi=rssi,
                distance_m=distance,
            ))

        devices.sort(key=lambda x: x.rssi, reverse=True)
        print(f"[BLE] Nalezeno {len(devices)} zarizeni")

    except Exception as e:
        print(f"[BLE] Chyba pri skenovani: {e}")

    return devices


def ble_scan_sync(timeout: float = 5.0) -> List[BleDevice]:
    """
    Synchronní wrapper pro BLE sken.
    Bezpečně volá asyncio z synchronního kontextu.
    """
    try:
        # Zkusíme získat existující event loop
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # Jsme v běžícím async kontextu — vytvoříme nový thread
            import concurrent.futures
            with concurrent.futures.ThreadPoolExecutor() as pool:
                future = pool.submit(asyncio.run, ble_scan_async(timeout))
                return future.result(timeout=timeout + 5)
        else:
            return loop.run_until_complete(ble_scan_async(timeout))
    except RuntimeError:
        # Žádný event loop — vytvoříme nový
        return asyncio.run(ble_scan_async(timeout))


def ble_fingerprint(devices: List[BleDevice]) -> dict:
    """
    Vytvoří BLE fingerprint z nalezených zařízení.
    Vrací slovník {address: {name, rssi, distance_m}}.
    """
    fp = {}
    for dev in sorted(devices, key=lambda x: x.rssi, reverse=True):
        fp[dev.address] = {
            "name": dev.name,
            "rssi": dev.rssi,
            "distance_m": dev.distance_m,
        }
    return fp


def estimate_ble_position_change(fp1: dict, fp2: dict) -> float:
    """
    Odhadne relativní změnu pozice mezi dvěma BLE fingerprinty.
    Stejná logika jako Wi-Fi: vrací skóre 0-1.
    """
    if not fp1 or not fp2:
        return 0.5

    common = set(fp1.keys()) & set(fp2.keys())
    if not common:
        return 1.0

    total_diff = 0
    for addr in common:
        rssi1 = fp1[addr]["rssi"]
        rssi2 = fp2[addr]["rssi"]
        total_diff += abs(rssi1 - rssi2)

    avg_diff = total_diff / len(common)
    score = min(avg_diff / 30.0, 1.0)  # BLE RSSI je méně stabilní

    # Penalizace za zařízení viditelná jen jedním skenem
    all_addrs = set(fp1.keys()) | set(fp2.keys())
    overlap_ratio = len(common) / len(all_addrs)
    score = score * 0.7 + (1 - overlap_ratio) * 0.3

    return round(score, 3)


# ─── Standalone test ──────────────────────────────────────────

if __name__ == "__main__":
    print("Skenuji BLE zarizeni...")
    devices = ble_scan_sync(timeout=5.0)
    print(f"Nalezeno {len(devices)} zarizeni:")
    for dev in devices:
        print(f"  {dev.name:30s} | {dev.address} | {dev.rssi:4d} dBm | ~{dev.distance_m:.1f}m")

    fp = ble_fingerprint(devices)
    print(f"\nFingerprint ({len(fp)} zarizeni)")
