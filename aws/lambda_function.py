import json
import os
import urllib.request
import urllib.error
import time
import base64

API_URL = os.environ.get("EC2_API_URL", "").rstrip("/")

def response(status, body):
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json"},
        "body": json.dumps(body)
    }

def lambda_handler(event, context):
    start = time.time()

    try:
        body = event.get("body") or "{}"

        if event.get("isBase64Encoded"):
            body = base64.b64decode(body).decode("utf-8")

        data = json.loads(body)

        required = [
            "MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"
        ]

        if not isinstance(data, dict):
            return response(400, {"error": "JSON body must be an object"})

        missing = [key for key in required if key not in data]

        if missing:
            return response(400, {
                "error": "Missing required fields",
                "missing": missing
            })

        if not API_URL:
            return response(503, {"error": "EC2_API_URL is not configured"})

        request = urllib.request.Request(
            API_URL + "/predict",
            data=json.dumps(data).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=25) as result:
            output = json.loads(result.read().decode("utf-8"))

        if isinstance(output, dict):
            output["lambda_latency_ms"] = round(
                (time.time() - start) * 1000, 2
            )

        print(json.dumps({"status": 200, "lambda_latency_ms": output.get("lambda_latency_ms")}))
        return response(200, output)

    except json.JSONDecodeError:
        return response(400, {"error": "Invalid JSON"})

    except urllib.error.HTTPError as error:
        return response(error.code, {
            "error": error.read().decode("utf-8")
        })

    except Exception as error:
        print("Lambda error:", str(error))
        return response(502, {"error": "Upstream API unavailable"})
