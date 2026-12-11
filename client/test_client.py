import argparse
import sys
import time
import httpx

FEATURES = {
    "MedInc": 5.0,
    "HouseAge": 20.0,
    "AveRooms": 5.0,
    "AveBedrms": 1.0,
    "Population": 1000.0,
    "AveOccup": 3.0,
    "Latitude": 36.0,
    "Longitude": -120.0,
}


def main():
    parser = argparse.ArgumentParser(description="PropVal API verification client")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")
    results = []

    def check(name, method, path, expected, **kwargs):
        started = time.perf_counter()
        try:
            response = httpx.request(method, base + path, timeout=30, **kwargs)
            elapsed = (time.perf_counter() - started) * 1000
            passed = response.status_code == expected
            results.append((name, passed, response.status_code, elapsed))
            print(f"{chr(80)+chr(65)+chr(83)+chr(83) if passed else chr(70)+chr(65)+chr(73)+chr(76)} | {name} | HTTP {response.status_code} | {elapsed:.1f} ms")
            if not passed:
                print(response.text[:500])
            return response
        except Exception as exc:
            results.append((name, False, "ERROR", 0))
            print(f"FAIL | {name} | {exc}")
            return None

    health = check("Health", "GET", "/health", 200)
    if health and health.status_code == 200:
        print("  ", health.json())

    info = check("Model info", "GET", "/model/info", 200)
    if info and info.status_code == 200:
        print("  Model:", info.json().get("model_version"))

    for index in range(3):
        payload = dict(FEATURES)
        payload["MedInc"] = 3.0 + index
        check(f"Single prediction {index + 1}", "POST", "/predict", 200, json=payload)

    invalid = dict(FEATURES)
    invalid["MedInc"] = -1
    check("Invalid input returns 422", "POST", "/predict", 422, json=invalid)

    batch = {"records": [dict(FEATURES), dict(FEATURES), dict(FEATURES)]}
    check("Batch prediction (3 records)", "POST", "/predict/batch", 200, json=batch)

    stats = check("Serving statistics", "GET", "/stats", 200)
    if stats and stats.status_code == 200:
        print("  Total predictions:", stats.json().get("total_predictions"))

    check("Model reload", "POST", "/model/reload", 200)

    print("--- TEST SUMMARY ---")
    passed = sum(item[1] for item in results)
    print(f"Passed: {passed}/{len(results)}")
    print("Failed:", len(results) - passed)
    if passed != len(results):
        sys.exit(1)


if __name__ == "__main__":
    main()
