#include <SD.h>
#include <SPI.h>
#include <Wire.h>
#include <LiquidCrystal_I2C.h>

LiquidCrystal_I2C lcd(0x27, 16, 2);

//
// PINS
// 1. PINS BUTTONS
// 2. PIN OPTRON: PC817 -> Frequncy
// 3. PIN ZMPT101B -> Voltage
// 4. PIN SD CARD
//
const int PIN_OPTO = 2;
const int PIN_ZMPT = A2;
const int PIN_SD_CS = 10;
const int BTN_PINS[4] = {3, 4, 5, 6};

//
// OPTOCOUPLER PULSE MESURMENT
//
volatile unsigned long fallTimeUs = 0;
volatile unsigned long lastFallUs = 0;
volatile unsigned long pulseWidthUs = 0;
volatile unsigned long periodUs = 0;
volatile unsigned long lastPulseMillis = 0;

//
// CALIBRATIONS & TIMERS & STATES
//
const float CALIB_ZMPT_RMS = 2.1237; 
unsigned long lastUpdate = 0;

bool sdReady = false;
bool isRecording = false;
bool markFlag = false;
bool backlightOn = true;
bool displayOn = true;
unsigned long logPoints = 0;

File logFile;
char fileName[13] = "LOG_00.CSV";
unsigned long lastBtnPress[4] = {0, 0, 0, 0};
void lcdPrintInit();

//
// SETUP
//
void setup() {
  Serial.begin(115200);
  pinMode(PIN_ZMPT, INPUT);
  pinMode(PIN_OPTO, INPUT_PULLUP);

  for (int i = 0; i < 4; i++) {
    pinMode(BTN_PINS[i], INPUT_PULLUP);
  }

  sdReady = SD.begin(PIN_SD_CS);
  attachInterrupt(digitalPinToInterrupt(PIN_OPTO), optoISR, CHANGE);
  lcdPrintInit();
}

//
// LCD PINT INIT
//
void lcdPrintInit() {
  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("Freq & RMS Mon.");
  lcd.setCursor(0, 1);
  if (sdReady) {
    lcd.print("SD Card: OK!");
  } else {
    lcd.print("SD Card: ERROR!");
  }
  delay(3000);
  lcd.clear();
}

//
// Handling Optocoupler (PC817) Interrupt Events 
//
void optoISR() {
  unsigned long nowUs = micros();
  if (digitalRead(PIN_OPTO) == LOW) {
    if (lastFallUs > 0) {
      periodUs = nowUs - lastFallUs;
    }
    lastFallUs = nowUs;
    fallTimeUs = nowUs;
  } else {
    if (fallTimeUs > 0) {
      pulseWidthUs = nowUs - fallTimeUs;
      lastPulseMillis = millis();
    }
  }
}

//
// TRUE RMS
//
 float readVoltageRMS() {
  const uint32_t sampleWindowMs = 40; // 2 повних періоди для 50 Гц
  uint32_t startMs = millis();
  
  uint32_t count = 0;
  float sumRaw = 0;
  float sumSq = 0;

  float mean = 0.0;
  float m2 = 0.0;

  while (millis() - startMs < sampleWindowMs) {
    int raw = analogRead(PIN_ZMPT); // A3
    count++;
    float delta = raw - mean;
    mean += delta / count;
    float delta2 = raw - mean;
    m2 += delta * delta2;
  }

  if (count < 2) return 0.0;
  float rmsAdc = sqrt(m2 / count);
  float voltageRMS = rmsAdc * CALIB_ZMPT_RMS;

  if (voltageRMS < 15.0) return 0.0;
  return voltageRMS;
}

//
// SD CARD: File name
//
bool startNewLogFile() {
  if (!sdReady) return false;
  for (uint8_t i = 0; i < 100; i++) {
    sprintf(fileName, "LOG_%02d.CSV", i);

    if (!SD.exists(fileName)) {
      logFile = SD.open(fileName, FILE_WRITE);
      if (logFile) {
        logFile.println("time_ms,voltage_rms_V,freq_Hz,pulse_us,event");
        logFile.flush();
        logPoints = 0;
        return true;
      }
    }
  }
  return false;
}

//
// BUTTONS
//
void handleButtons(unsigned long now) {
  for (int i = 0; i < 4; i++) {
    if (digitalRead(BTN_PINS[i]) == LOW && (now - lastBtnPress[i] > 250)) {
      lastBtnPress[i] = now;
      Serial.print("Pressed BTN D");
      Serial.println(BTN_PINS[i]);

      if (i == 0) { // D3: СТАРТ / СТОП запису
        if (!isRecording) {
          if (startNewLogFile()) {
            isRecording = true;

            if (displayOn) {
              lcd.setCursor(0, 1);
              lcd.print("REC STARTED!");
            }
          } else {
            if (displayOn) {
              lcd.setCursor(0, 1);
              lcd.print("REC START FAIL!");
            }
          }
        } else {
          isRecording = false;
          if (logFile) {
            logFile.flush();
            logFile.close();
          }

          if (displayOn) {
            lcd.setCursor(0, 1);
            lcd.print("REC STOPPED!");
          }
        }
        lastUpdate = now;
      } 
      else if (i == 1) { // D4: Підсвітка дисплея
        backlightOn = !backlightOn;
        if (backlightOn) lcd.backlight();
        else lcd.noBacklight();
      } 
      else if (i == 2) { // D5: Вимкнення/увімкнення самого екрана
        displayOn = !displayOn;
        if (displayOn) lcd.display();
        else lcd.noDisplay();
      } 
      else if (i == 3) { // D6: Ручний маркер події в лог
        markFlag = true;
      }
    }
  }
}

//
// LOOP
//
void loop() {
  unsigned long now = millis();
  handleButtons(now);

  if (now - lastUpdate >= 500) {
    lastUpdate = now;

    noInterrupts();
    unsigned long per = periodUs;
    unsigned long pWidth = pulseWidthUs;
    unsigned long lastPulse = lastPulseMillis;
    interrupts();

    float freqHz = 0.0;
    if ((now - lastPulse <= 100) && per > 0) {
      freqHz = (1000000.0 / per) / 2.0;
    } else {
      per = 0;
      pWidth = 0;
    }

    float voltageRMS = readVoltageRMS();

    // Запис на SD-карту, якщо активний режим REC
    if (isRecording && logFile) {
      logFile.print(now);
      logFile.print(",");
      logFile.print(voltageRMS, 2);
      logFile.print(",");
      logFile.print(freqHz, 3);
      logFile.print(",");
      logFile.print(pWidth);
      logFile.print(",");
      logFile.println(markFlag ? "MARK" : "");
      logFile.flush();
      markFlag = false;
      logPoints++;
    }

    // Оновлення екрана (якщо екран увімкнений)
    if (displayOn) {
      lcd.setCursor(0, 0);
      lcd.print("U:");
      lcd.print(voltageRMS, 1);
      lcd.print(",V:");
      lcd.print(freqHz, 2);
      lcd.print("H");

      lcd.setCursor(0, 1);
      if (!sdReady) {
        lcd.print("NO SD CARD!");
      } else if (isRecording) {
        lcd.print("REC, ");
        lcd.print(fileName);
        lcd.print(", ");
        lcd.print(logPoints);
      } else {
        lcd.print("IDLE | P:");
        lcd.print(pWidth);
        lcd.print("us   ");
      }
    }
  }

  int voltage_current = analogRead(PIN_ZMPT);
  Serial.println(voltage_current);
}