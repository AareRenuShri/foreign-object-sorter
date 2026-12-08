/*
 * Camera-Guided Foreign Object Sorter — Solenoid & Air Pump Controller
 * Target: Arduino Uno / Nano / ESP32
 *
 * Serial protocol (115200 baud, newline-terminated):
 *   FIRE,<delay_ms>,<pulse_ms>,<track_id>\n
 *   PING\n  -> PONG\n
 *
 * Uses a non-blocking ring buffer with micros() timing so rapid consecutive
 * ejections never block UART reception.
 */

#include <Arduino.h>

constexpr uint8_t PIN_SOLENOID_MOSFET = 5;  // Logic-level N-MOSFET gate (e.g., IRLZ44N)
constexpr uint8_t PIN_AIR_PUMP_RELAY  = 6;  // Air compressor / pump enable
constexpr uint8_t PIN_STATUS_LED      = LED_BUILTIN;
constexpr uint8_t MAX_QUEUE           = 16;

struct PulseJob {
  bool active;
  bool firing;
  uint32_t start_us;
  uint32_t end_us;
  uint16_t track_id;
};

PulseJob jobQueue[MAX_QUEUE];
String rxBuffer = "";

void enqueuePulse(uint32_t delay_ms, uint32_t pulse_ms, uint16_t track_id) {
  uint32_t now_us = micros();
  for (uint8_t i = 0; i < MAX_QUEUE; i++) {
    if (!jobQueue[i].active) {
      jobQueue[i].active   = true;
      jobQueue[i].firing   = false;
      jobQueue[i].start_us = now_us + (delay_ms * 1000UL);
      jobQueue[i].end_us   = jobQueue[i].start_us + (pulse_ms * 1000UL);
      jobQueue[i].track_id = track_id;
      Serial.print("ACK,");
      Serial.println(track_id);
      return;
    }
  }
  Serial.println("ERR,QUEUE_FULL");
}

void processSerialLine(const String& line) {
  if (line == "PING") {
    Serial.println("PONG");
    return;
  }
  if (line.startsWith("FIRE,")) {
    int c1 = line.indexOf(',', 5);
    int c2 = line.indexOf(',', c1 + 1);
    if (c1 > 0 && c2 > c1) {
      uint32_t delay_ms = (uint32_t)line.substring(5, c1).toInt();
      uint32_t pulse_ms = (uint32_t)line.substring(c1 + 1, c2).toInt();
      uint16_t track_id = (uint16_t)line.substring(c2 + 1).toInt();
      pulse_ms = constrain(pulse_ms, 5UL, 250UL);
      enqueuePulse(delay_ms, pulse_ms, track_id);
    }
  }
}

void setup() {
  pinMode(PIN_SOLENOID_MOSFET, OUTPUT);
  pinMode(PIN_AIR_PUMP_RELAY, OUTPUT);
  pinMode(PIN_STATUS_LED, OUTPUT);

  digitalWrite(PIN_SOLENOID_MOSFET, LOW);
  digitalWrite(PIN_AIR_PUMP_RELAY, HIGH);  // Energize air pump on belt run
  digitalWrite(PIN_STATUS_LED, LOW);

  for (uint8_t i = 0; i < MAX_QUEUE; i++) {
    jobQueue[i].active = false;
  }

  Serial.begin(115200);
  Serial.println("READY,SOLENOID_CTRL_V1");
}

void loop() {
  while (Serial.available() > 0) {
    char ch = (char)Serial.read();
    if (ch == '\n' || ch == '\r') {
      if (rxBuffer.length() > 0) {
        rxBuffer.trim();
        processSerialLine(rxBuffer);
        rxBuffer = "";
      }
    } else if (rxBuffer.length() < 64) {
      rxBuffer += ch;
    }
  }

  uint32_t now_us = micros();
  bool anyFiring = false;

  for (uint8_t i = 0; i < MAX_QUEUE; i++) {
    if (!jobQueue[i].active) continue;

    if (!jobQueue[i].firing && (int32_t)(now_us - jobQueue[i].start_us) >= 0) {
      jobQueue[i].firing = true;
    }
    if (jobQueue[i].firing) {
      if ((int32_t)(now_us - jobQueue[i].end_us) >= 0) {
        jobQueue[i].active = false;
        jobQueue[i].firing = false;
        Serial.print("DONE,");
        Serial.println(jobQueue[i].track_id);
      } else {
        anyFiring = true;
      }
    }
  }

  digitalWrite(PIN_SOLENOID_MOSFET, anyFiring ? HIGH : LOW);
  digitalWrite(PIN_STATUS_LED, anyFiring ? HIGH : LOW);
}
