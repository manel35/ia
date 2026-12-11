
import os
from datetime import datetime

# ======================
# LOG FILE
# ======================

LOG_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "login.txt"
)

# ======================
# KNOWLEDGE BASE
# ======================

malicious_ips = [
    "192.168.1.666",
    "10.0.0.99",
    "203.0.113.45"
]

suspicious_ports = [22, 23, 3389, 4444]

normal_connection_rate = 5
normal_login_attempts = 3

# ======================
# INFERENCE ENGINE
# ======================

def inference_engine(facts):

    alerts = []
    risk_score = 0

    # RULE 1: Known malicious IP
    if facts.get("source_ip") in malicious_ips:
        alerts.append("Known malicious IP detected")
        risk_score += 50

    # RULE 2: Port scanning
    if facts.get("connection_attempts", 0) > 10:
        if facts.get("time_period") == "60_seconds":
            alerts.append("Port scanning behavior detected")
            risk_score += 40

    # RULE 3: SSH brute force
    if facts.get("destination_port") == 22:
        if facts.get("failed_logins", 0) > 3:
            alerts.append("SSH brute force attempt detected")
            risk_score += 45

    # RULE 4: Suspicious port
    if facts.get("destination_port") in suspicious_ports:
        alerts.append(
            f"Suspicious port access: {facts.get('destination_port')}"
        )
        risk_score += 25

    # RULE 5: Oversized packet
    if facts.get("packet_size", 0) > 1500:
        alerts.append("Oversized packet detected")
        risk_score += 20

    # RULE 6: DNS attack detection
    if facts.get("dns_queries", 0) > 100:
        if facts.get("time_period") == "60_seconds":
            alerts.append("Suspicious DNS query flood detected")
            risk_score += 40

    # RULE 7: Data exfiltration detection
    if facts.get("outbound_bytes", 0) > 10_000_000:
        alerts.append("Possible data exfiltration detected")
        risk_score += 50

    # RULE 8: XSS detection
    payload = facts.get("http_payload", "").lower()

    xss_patterns = [
        "<script",
        "javascript:",
        "onerror=",
        "onload=",
        "<iframe"
    ]

    if any(pattern in payload for pattern in xss_patterns):
        alerts.append("Possible XSS attack detected")
        risk_score += 50

    # Save number of technical alerts
    technical_alert_count = len(alerts)

    # =================================
    # CONTEXT-AWARE RULES
    # =================================

    # RULE 9: Unusual activity outside business hours
    if not facts.get("business_hours", True):

        if facts.get("failed_logins", 0) > 3:
            alerts.append(
                "Suspicious login activity outside business hours"
            )
            risk_score += 10

        elif facts.get("destination_port") in [22, 3389]:
            if facts.get("connection_attempts", 0) > 5:
                alerts.append(
                    "Unusual remote access outside business hours"
                )
                risk_score += 10

    # RULE 10: Critical asset protection
    if facts.get("asset_criticality") == "high" and technical_alert_count > 0:
        alerts.append(
            "Target is a critical asset - increased security priority"
        )
        risk_score += 15

    elif facts.get("asset_criticality") == "medium" and technical_alert_count > 0:
        alerts.append(
            "Target is a medium-priority asset"
        )
        risk_score += 5

    # RULE 11: Unexpected destination port
    expected_ports = facts.get("expected_ports", [])

    if expected_ports:
        if facts.get("destination_port") not in expected_ports:
            alerts.append(
                "Unexpected port access for this destination server"
            )
            risk_score += 10

    # RULE 12: Trusted source context
    if facts.get("source_is_trusted", False):

        basic_alerts = [
            alert for alert in alerts
            if alert.startswith("Port scanning behavior")
            or alert.startswith("Suspicious port access")
        ]

        severe_alerts = [
            alert for alert in alerts
            if alert not in basic_alerts
        ]

        if basic_alerts and not severe_alerts:
            alerts.append(
                "Trusted source IP - reduced confidence in basic indicators"
            )
            risk_score -= 10

    # RULE 13: Multiple suspicious technical indicators
    if technical_alert_count >= 2:
        alerts.append(
            "MULTIPLE THREATS: High priority investigation needed"
        )
        risk_score += 30

    # Keep risk score between 0 and 100
    risk_score = max(0, min(risk_score, 100))

    return alerts, risk_score


# ======================
# SAVE RESULTS TO LOG
# ======================

def save_to_log(event_name, event_facts, alerts, risk_score, decision):

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(LOG_FILE, "a", encoding="utf-8") as file:

        file.write("\n" + "=" * 60 + "\n")
        file.write("AI CYBERSECURITY - EXPERT SYSTEM LOG\n")
        file.write(f"Timestamp: {timestamp}\n")
        file.write(f"Event: {event_name}\n")

        file.write("\nFACTS OBSERVED:\n")
        for key, value in event_facts.items():
            file.write(f" - {key}: {value}\n")

        file.write("\nRULES TRIGGERED:\n")
        if alerts:
            for alert in alerts:
                file.write(f"WARNING: {alert}\n")
        else:
            file.write("No rules triggered - Normal traffic\n")

        file.write(f"\nRISK SCORE: {risk_score}/100\n")
        file.write(f"DECISION: {decision}\n")
        file.write("=" * 60 + "\n")


# ======================
# ANALYZE EVENT
# ======================

def analyze_event(event_facts, event_name):

    print("\n" + "=" * 50)
    print("EXPERT SYSTEM IDS - ANALYSIS")
    print("=" * 50)

    print(f"EVENT: {event_name}")
    print("\nFACTS OBSERVED:")

    for key, value in event_facts.items():
        print(f" - {key}: {value}")

    alerts, risk_score = inference_engine(event_facts)

    print("\nRULES TRIGGERED:")

    if alerts:
        for alert in alerts:
            print(f"WARNING: {alert}")
    else:
        print("No rules triggered - Normal traffic")

    print(f"\nRISK SCORE: {risk_score}/100")

    if risk_score >= 70:
        decision = "HIGH RISK - Immediate investigation required"
    elif risk_score >= 40:
        decision = "MEDIUM RISK - Send to security analyst"
    else:
        decision = "LOW RISK - Log and monitor"

    print(f"DECISION: {decision}")
    print("=" * 50)

    save_to_log(
        event_name, event_facts, alerts, risk_score, decision
    )

    print(f"Results saved to: {LOG_FILE}")

    return alerts, risk_score, decision


# ======================
# SCENARIO 1: NORMAL TRAFFIC
# ======================

normal_event = {
    "source_ip": "192.168.1.50",
    "destination_ip": "10.0.0.50",
    "destination_port": 443,
    "protocol": "TCP",
    "connection_attempts": 2,
    "time_period": "60_seconds",
    "failed_logins": 0,
    "packet_size": 500,
    "dns_queries": 5,
    "outbound_bytes": 5000,
    "http_payload": "Hello, welcome to our website",

    # Contextual information
    "source_is_trusted": True,
    "business_hours": True,
    "asset_criticality": "low",
    "expected_ports": [80, 443]
}


# ======================
# SCENARIO 2: PORT SCANNING
# ======================

port_scan_event = {
    "source_ip": "192.168.2.100",
    "destination_ip": "10.0.0.50",
    "destination_port": 22,
    "protocol": "TCP",
    "connection_attempts": 25,
    "time_period": "60_seconds",
    "failed_logins": 0,
    "packet_size": 64,
    "dns_queries": 5,
    "outbound_bytes": 5000,
    "http_payload": "",

    # Contextual information
    "source_is_trusted": False,
    "business_hours": False,
    "asset_criticality": "medium",
    "expected_ports": [80, 443]
}


# ======================
# SCENARIO 3: SSH BRUTE FORCE
# ======================

ssh_bruteforce_event = {
    "source_ip": "203.0.113.45",
    "destination_ip": "10.0.0.50",
    "destination_port": 22,
    "protocol": "TCP",
    "connection_attempts": 5,
    "time_period": "60_seconds",
    "failed_logins": 8,
    "packet_size": 200,
    "dns_queries": 5,
    "outbound_bytes": 5000,
    "http_payload": "",

    # Contextual information
    "source_is_trusted": False,
    "business_hours": False,
    "asset_criticality": "high",
    "expected_ports": [443]
}


# ======================
# SCENARIO 4: DNS ATTACK
# ======================

dns_attack_event = {
    "source_ip": "192.168.2.150",
    "destination_ip": "10.0.0.53",
    "destination_port": 53,
    "protocol": "UDP",
    "connection_attempts": 150,
    "time_period": "60_seconds",
    "failed_logins": 0,
    "packet_size": 512,
    "dns_queries": 150,
    "outbound_bytes": 5000,
    "http_payload": "",

    # Contextual information
    "source_is_trusted": False,
    "business_hours": True,
    "asset_criticality": "high",
    "expected_ports": [53]
}


# ======================
# SCENARIO 5: DATA EXFILTRATION
# ======================

data_exfiltration_event = {
    "source_ip": "192.168.1.80",
    "destination_ip": "198.51.100.20",
    "destination_port": 443,
    "protocol": "TCP",
    "connection_attempts": 5,
    "time_period": "60_seconds",
    "failed_logins": 0,
    "packet_size": 1400,
    "dns_queries": 5,
    "outbound_bytes": 15000000,
    "http_payload": "",

    # Contextual information
    "source_is_trusted": True,
    "business_hours": True,
    "asset_criticality": "high",
    "expected_ports": [443]
}


# ======================
# SCENARIO 6: XSS ATTACK
# ======================

xss_attack_event = {
    "source_ip": "192.168.1.90",
    "destination_ip": "10.0.0.80",
    "destination_port": 80,
    "protocol": "TCP",
    "connection_attempts": 3,
    "time_period": "60_seconds",
    "failed_logins": 0,
    "packet_size": 800,
    "dns_queries": 5,
    "outbound_bytes": 5000,
    "http_payload": "<script>alert('XSS')</script>",

    # Contextual information
    "source_is_trusted": False,
    "business_hours": True,
    "asset_criticality": "medium",
    "expected_ports": [80, 443]
}


# ======================
# RUN ALL SIX SCENARIOS
# ======================

print("\nSCENARIO 1: NORMAL TRAFFIC")
analyze_event(normal_event, "Normal Traffic")

print("\nSCENARIO 2: PORT SCANNING ATTACK")
analyze_event(port_scan_event, "Port Scanning Attack")

print("\nSCENARIO 3: SSH BRUTE FORCE")
analyze_event(ssh_bruteforce_event, "SSH Brute Force")

print("\nSCENARIO 4: DNS ATTACK")
analyze_event(dns_attack_event, "DNS Attack")

print("\nSCENARIO 5: DATA EXFILTRATION")
analyze_event(data_exfiltration_event, "Data Exfiltration")

print("\nSCENARIO 6: XSS CROSS-SITE SCRIPTING")
analyze_event(xss_attack_event, "XSS Attack")

print("\nAll six scenarios analyzed successfully.")
print("Check login.txt for the saved results.")
