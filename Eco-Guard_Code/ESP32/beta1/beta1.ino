/* ESP32: TDS + pH + Turbidity -> POST JSON ke Flask API (app_esp32_simple.py)
   - Ganti WIFI_SSID / WIFI_PASS / serverUrl sebelum upload
   - Mengirim JSON:
     { "tds": 123.4, "ph": 7.12, "turbidity": 1.0000034, "device":"esp32-1", "timestamp":"2025-02-15T12:30:00+07:00" }
*/

#include <WiFi.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>
#include <Preferences.h>
#include <time.h>

LiquidCrystal_I2C lcd(0x27, 16, 2);
Preferences prefs;

// ----------- Konfigurasi jaringan & server -------------
const char* WIFI_SSID = "PUREDROP_WIFI";
const char* WIFI_PASS = "12345678";
// GANTI dengan alamat server Flask yang bisa dijangkau ESP32 (pakai IP PC di LAN)
const char* serverUrl = "http://192.168.41.97:5000/api/v1/readings";

const char* ntpServer = "pool.ntp.org";
const long  gmtOffset_sec = 7 * 3600; // Asia/Jakarta
const int   daylightOffset_sec = 0;

// ----------- Pins & ADC / kalibrasi (dari sketsa awal) -------------
#define PH_SENSOR_PIN 34
#define TDS_SENSOR_PIN 35
#define TURB_SENSOR_PIN 32

const float VREF = 3.3;
const int ADC_MAX = 4095;

float ph_calibration_value = 21.34 + 1.5; // dari sketsa mu
float ph_offset = 2.4;

float tds_calibration_factor = 0.5;
float temperature_c = 25.0;

// turbidity mapping
float turb_v0 = NAN;
float turb_a  = 1.0;
float turb_b  = 0.0;

// buffers
int buffer_tds[10], buffer_ph[10], buffer_turb[10], temp;
unsigned long avgval_tds, avgval_ph, avgval_turb;

// upload interval (ms)
const unsigned long UPLOAD_INTERVAL_MS = 5000;
unsigned long lastUpload = 0;

String deviceId = "esp32-1";

// forward declarations (fungsi ukur dari sketsa mu)
float measure_ec25_from_pin(int pin);
void do_tds_calibration(float known_ppm);
float measure_turbidity_from_pin(int pin);
float measure_voltage_from_pin(int pin);
void print_tdbg();

// ---------- Utility WiFi / Time -------------
void connectWiFi() {
  if (WiFi.status() == WL_CONNECTED) return;
  Serial.print("Connecting to WiFi ");
  Serial.print(WIFI_SSID);
  WiFi.mode(WIFI_STA);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  int attempts = 0;
  while (WiFi.status() != WL_CONNECTED && attempts < 30) {
    delay(500);
    Serial.print(".");
    attempts++;
  }
  Serial.println();
  if (WiFi.status() == WL_CONNECTED) {
    Serial.print("Connected, IP: ");
    Serial.println(WiFi.localIP());
    // setup NTP/time
    configTime(gmtOffset_sec, daylightOffset_sec, ntpServer);
    struct tm timeinfo;
    int tries = 0;
    while (!getLocalTime(&timeinfo) && tries < 5) {
      delay(1000);
      tries++;
    }
    if (tries < 5) Serial.println("NTP sync (quick) ok");
    else Serial.println("NTP may not be synced yet");
  } else {
    Serial.println("WiFi failed");
  }
}

String getISOTime() {
  struct tm timeinfo;
  if (!getLocalTime(&timeinfo)) return String("unknown");
  char buf[40];
  strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%S", &timeinfo);
  // buat offset +07:00
  int hours = (int)(gmtOffset_sec / 3600);
  char tz[8];
  snprintf(tz, sizeof(tz), "%+03d:00", hours);
  String iso = String(buf) + String(tz); // contoh: 2025-02-15T12:30:00+07:00
  return iso;
}

// ---------- HTTP POST upload ----------
bool upload_reading(float tds, float ph, float turb) {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi not connected, skipping upload");
    return false;
  }

  HTTPClient http;
  http.begin(serverUrl);
  http.addHeader("Content-Type", "application/json");

  String timestamp = getISOTime(); // selalu kirim (bisa "unknown")

  // build JSON payload (format sesuai app_esp32_simple.py)
  String payload = "{";
  payload += "\"tds\":";
  payload += String(tds, 2);
  payload += ",\"ph\":";
  payload += String(ph, 2);
  payload += ",\"turbidity\":";
  payload += String(turb, 6);
  payload += ",\"device\":\"";
  payload += deviceId;
  payload += "\",\"timestamp\":\"";
  payload += timestamp;
  payload += "\"}";

  Serial.print("POST -> ");
  Serial.println(payload);

  // pastikan WiFi masih terhubung
    if (WiFi.status() != WL_CONNECTED) {
      connectWiFi();
    }
    int httpCode = http.POST(payload);
    if (httpCode > 0) {
      Serial.print("HTTP code: "); Serial.println(httpCode);
      Serial.println(http.getString());
    } else {
      Serial.print("HTTP failed: ");
      Serial.println(http.errorToString(httpCode));
    }


  //int httpCode = http.POST(payload);
  if (httpCode > 0) {
    String resp = http.getString();
    Serial.printf("HTTP %d resp: %s\n", httpCode, resp.c_str());
  } else {
    Serial.printf("HTTP failed: %s\n", http.errorToString(httpCode).c_str());
  }
  http.end();
  return (httpCode == 200 || httpCode == 201);
}

// ---------- Setup ----------
void setup() {
  Wire.begin();
  Serial.begin(115200);
  delay(500);
  analogReadResolution(12);

  analogSetPinAttenuation(PH_SENSOR_PIN, ADC_11db);
  analogSetPinAttenuation(TDS_SENSOR_PIN, ADC_11db);
  analogSetPinAttenuation(TURB_SENSOR_PIN, ADC_11db);

  lcd.init();
  lcd.backlight();
  lcd.clear();

  prefs.begin("sensors", false);
  if (prefs.isKey("tds_cf")) {
    tds_calibration_factor = prefs.getFloat("tds_cf", 0.5);
    Serial.print("Loaded TDS factor: "); Serial.println(tds_calibration_factor, 6);
  }
  if (prefs.isKey("turb_v0")) { turb_v0 = prefs.getFloat("turb_v0", NAN); Serial.print("Loaded turb_v0="); Serial.println(turb_v0,6); }
  if (prefs.isKey("turb_a"))  { turb_a  = prefs.getFloat("turb_a", 1.0); Serial.print("Loaded turb_a="); Serial.println(turb_a,6); }
  if (prefs.isKey("turb_b"))  { turb_b  = prefs.getFloat("turb_b", 0.0); Serial.print("Loaded turb_b="); Serial.println(turb_b,6); }

  Serial.println("Ready. Use serial commands for calibration (c tc0 tc <ntu> tdbg).");

  connectWiFi();
}

// ---------- Main loop ----------
void loop() {
  // serial command handling (kalibrasi) tetap seperti sketsa lama
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() == 0) {}
    else if (line.equalsIgnoreCase("tdbg")) {
      print_tdbg();
    }
    else if (line.charAt(0) == 'c') {
      float known = 0;
      int sp = line.indexOf(' ');
      if (sp > 0) known = line.substring(sp + 1).toFloat();
      if (known > 0) {
        Serial.print("Starting calibration with known ppm = "); Serial.println(known);
        do_tds_calibration(known);
      } else Serial.println("Format kalibrasi salah. Contoh: c 500");
    }
    else if (line.equalsIgnoreCase("tc0")) {
      Serial.println("Measure V0 (air jernih). Tunggu...");
      float v0 = measure_voltage_from_pin(TURB_SENSOR_PIN);
      turb_v0 = v0;
      prefs.putFloat("turb_v0", turb_v0);
      Serial.print("Saved turb_v0 = "); Serial.println(turb_v0, 6);
    }
    else if (line.startsWith("tc ")) {
      int sp = line.indexOf(' ');
      float known_ntu = 0.0;
      if (sp > 0) known_ntu = line.substring(sp + 1).toFloat();
      if (known_ntu <= 0.0) Serial.println("Format salah. Contoh: tc 200");
      else {
        if (isnan(turb_v0)) Serial.println("Error: turb_v0 belum diset. Jalankan 'tc0' dulu.");
        else {
          Serial.print("Measuring V1 for NTU = "); Serial.println(known_ntu);
          float v1 = measure_voltage_from_pin(TURB_SENSOR_PIN);
          Serial.print("Measured V1 = "); Serial.println(v1, 6);
          float ntu0 = 0.0;
          float a = (known_ntu - ntu0) / (v1 - turb_v0);
          float b = ntu0 - a * turb_v0;
          turb_a = a; turb_b = b;
          prefs.putFloat("turb_a", turb_a);
          prefs.putFloat("turb_b", turb_b);
          Serial.print("Saved turb_a = "); Serial.println(turb_a, 6);
          Serial.print("Saved turb_b = "); Serial.println(turb_b, 6);
        }
      }
    }
    else {
      Serial.print("Perintah tidak dikenali: "); Serial.println(line);
    }
  }

  // --- Baca sensor seperti semula ---
  for (int i = 0; i < 10; i++) { buffer_ph[i] = analogRead(PH_SENSOR_PIN); delay(8); }
  for (int i = 0;i<9;i++) for (int j=i+1;j<10;j++) if (buffer_ph[i] > buffer_ph[j]) { temp=buffer_ph[i]; buffer_ph[i]=buffer_ph[j]; buffer_ph[j]=temp; }
  avgval_ph = 0; for (int i=2;i<8;i++) avgval_ph += buffer_ph[i];
  float avg_ph = (float)avgval_ph / 6.0;
  float volt_ph = avg_ph * VREF / ADC_MAX;
  float ph_act = -5.70 * volt_ph + ph_calibration_value;

  float ec25 = measure_ec25_from_pin(TDS_SENSOR_PIN);
  float tds_ppm = ec25 * tds_calibration_factor;

  float turbidity_ntu = measure_turbidity_from_pin(TURB_SENSOR_PIN);

  // Serial / LCD output
  float ph_display = ph_act - ph_offset;
  Serial.print("pH: "); Serial.println(ph_display, 2);
  Serial.print("TDS: "); Serial.print(tds_ppm, 0); Serial.println(" ppm");
  Serial.print("Turbidity: "); Serial.print(turbidity_ntu, 2); Serial.println(" NTU");
  Serial.println("----------------------");

  lcd.clear();
  lcd.setCursor(0,0);
  lcd.print("pH:"); lcd.print(ph_display, 2);
  lcd.setCursor(0,1);
  static bool lcd_toggle = false;
  if (lcd_toggle) { lcd.print("TDS:"); lcd.print(tds_ppm, 0); lcd.print("ppm"); }
  else { lcd.print("TURB:"); lcd.print(turbidity_ntu, 1); lcd.print("NTU"); }
  lcd_toggle = !lcd_toggle;

  // --- Upload periodik ke Flask ---
  unsigned long now = millis();
  if (now - lastUpload >= UPLOAD_INTERVAL_MS) {
    lastUpload = now;
    bool ok = upload_reading(tds_ppm, ph_display, turbidity_ntu);
    if (ok) Serial.println("Upload OK");
    else Serial.println("Upload failed or skipped");
  }

  delay(1000);
}


// -------------- FUNGSI-FUNGSI DARI SKETSA TDS/TURBIDITY --------------
float measure_ec25_from_pin(int pin) {
  for (int i = 0; i < 10; i++) { buffer_tds[i] = analogRead(pin); delay(8); }
  for (int i = 0; i < 9; i++) for (int j = i+1; j < 10; j++) if (buffer_tds[i] > buffer_tds[j]) { temp = buffer_tds[i]; buffer_tds[i] = buffer_tds[j]; buffer_tds[j] = temp; }
  avgval_tds = 0; for (int i = 2; i < 8; i++) avgval_tds += buffer_tds[i];
  float avg_tds = (float)avgval_tds / 6.0;
  float volt_tds = avg_tds * VREF / ADC_MAX;
  float v = volt_tds; float v2 = v*v; float v3 = v2*v;
  float ec = 133.42 * v3 - 255.86 * v2 + 857.39 * v; // µS/cm
  float compensation_coefficient = 1.0 + 0.02 * (temperature_c - 25.0);
  if (compensation_coefficient == 0) compensation_coefficient = 1.0;
  float ec25 = ec / compensation_coefficient;
  return ec25;
}

void do_tds_calibration(float known_ppm) {
  const int N = 5;
  float sum_ec25 = 0.0;
  for (int i = 0; i < N; i++) {
    float ec25 = measure_ec25_from_pin(TDS_SENSOR_PIN);
    Serial.print("Sample "); Serial.print(i+1); Serial.print(": EC25 = "); Serial.print(ec25, 2); Serial.println(" uS/cm");
    sum_ec25 += ec25; delay(800);
  }
  float avg_ec25 = sum_ec25 / (float)N;
  if (avg_ec25 <= 0.0) { Serial.println("Error: EC measurement invalid (<=0)."); return; }
  float new_factor = known_ppm / avg_ec25;
  prefs.putFloat("tds_cf", new_factor);
  tds_calibration_factor = new_factor;
  Serial.print("New TDS calibration factor = "); Serial.println(new_factor, 6);
  lcd.clear(); lcd.setCursor(0,0); lcd.print("TDS Cal saved");
  lcd.setCursor(0,1); lcd.print("f="); lcd.print(new_factor, 4);
  delay(1500);
}

float measure_voltage_from_pin(int pin) {
  int buf[10];
  for (int i = 0; i < 10; i++) { buf[i] = analogRead(pin); delay(8); }
  for (int i = 0; i < 9; i++) for (int j = i+1; j < 10; j++) if (buf[i] > buf[j]) { int t = buf[i]; buf[i] = buf[j]; buf[j] = t; }
  unsigned long sum = 0;
  for (int i = 2; i < 8; i++) sum += buf[i];
  float avg = (float)sum / 6.0;
  float volt = avg * VREF / ADC_MAX;
  return volt;
}

float measure_turbidity_from_pin(int pin) {
  float v = measure_voltage_from_pin(pin);
  float ntu = turb_a * v + turb_b;
  if (ntu < 0.0) ntu = 0.0;
  return ntu;
}

void print_tdbg() {
  Serial.println("=== TDBG START ===");
  int raw[10];
  for (int i = 0; i < 10; i++) {
    raw[i] = analogRead(TURB_SENSOR_PIN);
    Serial.print("ADC["); Serial.print(i); Serial.print("] = "); Serial.println(raw[i]);
    delay(50);
  }
  for (int i = 0; i < 9; i++) for (int j = i+1; j < 10; j++) if (raw[i] > raw[j]) { int t = raw[i]; raw[i] = raw[j]; raw[j] = t; }
  unsigned long sum = 0;
  for (int i = 2; i < 8; i++) sum += raw[i];
  float avg = (float)sum / 6.0;
  float volt = avg * VREF / ADC_MAX;
  Serial.print("avg ADC mid6 = "); Serial.println(avg);
  Serial.print("voltage = "); Serial.println(volt, 6);
  float rawpoly = -1120.4 * volt * volt + 5742.3 * volt - 4352.9;
  if (rawpoly < 0) rawpoly = 0;
  Serial.print("raw polynomial NTU = "); Serial.println(rawpoly, 4);
  float mapped = turb_a * volt + turb_b;
  Serial.print("mapped NTU (a*V+b) = "); Serial.println(mapped, 4);
  if (!isnan(turb_v0)) Serial.print("turb_v0 = "), Serial.println(turb_v0,6);
  Serial.print("turb_a = "); Serial.println(turb_a,6);
  Serial.print("turb_b = "); Serial.println(turb_b,6);
  Serial.println("=== TDBG END ===");
}
