#include <Wire.h>
#include <SPI.h>
#include <SD.h>
#include <LiquidCrystal_I2C.h>

// ==========================================
// 0. ОГОЛОШЕННЯ СТРУКТУР
// ==========================================
struct TrngPacket {
  int xorBit;
  int16_t ch1, ch2, ch3, ch4;
  unsigned long totalPackets;
  unsigned long rawBytes;
  bool hasNewData;
  char rawPreview[14];
  uint8_t previewIdx;
};

struct TimerInvUart {
  uint16_t gpioMask;       // Маска піна в регістрі GPIOA->IDR
  uint8_t state;           // 0: очікування старт-біта, 2..9: біти даних, 10: стоп-біт
  uint8_t tickCnt;         // Лічильник 4x-тіків таймера
  uint8_t shiftReg;        // Зсувний регістр байта
  volatile uint8_t rxBuf[256];
  volatile uint8_t head;
  volatile uint8_t tail;
};

// ==========================================
// 1. НАЛАШТУВАННЯ ПІНІВ STM32F103C8T6
// ==========================================
const int PIN_RX1 = PA10; // Модуль 1 (GPIOA Pin 10, інвертований вихід 6N137)
const int PIN_RX2 = PA3;  // Модуль 2 (GPIOA Pin 3,  інвертований вихід 6N137)

// microSD на стандартному SPI1 (CS=PA4, SCK=PA5, MISO=PA6, MOSI=PA7)
const int PIN_SD_CS = PA4;

// Світлодіоди індикації (PA0, PA1, PA2)
const int LED_MOD1 = PA0;   // Блимає при отриманні пакета від Модуля 1
const int LED_MOD2 = PA1;   // Блимає при отриманні пакета від Модуля 2
const int LED_REC  = PA2;   // Горить при активному записі на SD

// Кнопки (PB12, PB13, PB14)
const int BTN_PINS[3] = {PB12, PB13, PB14};
bool lastBtnState[3] = {HIGH, HIGH, HIGH};
unsigned long lastBtnTime[3] = {0, 0, 0};

// I2C (PB6 = SCL, PB7 = SDA)
LiquidCrystal_I2C lcd(0x27, 16, 2);
const uint8_t INA3221_ADDR = 0x40;
const float SHUNT_OHMS = 0.100f; // Шунти R100 (0.1 Ом)

// ==========================================
// 2. АПАРАТНИЙ ТАЙМЕР TIM2 (4x OVERSAMPLING @ 76800 Гц)
// ==========================================
HardwareTimer *uartTimer = nullptr;

TimerInvUart tuart1 = {(1U << 10), 0, 0, 0, {0}, 0, 0}; // PA10
TimerInvUart tuart2 = {(1U << 3),  0, 0, 0, {0}, 0, 0}; // PA3

inline void stepInvUart(struct TimerInvUart &u, uint32_t idr) {
  bool pinHigh = (idr & u.gpioMask) != 0;

  if (u.state == 0) {
    if (pinHigh) {
      u.state = 1;
      u.tickCnt = 0;
      u.shiftReg = 0;
    }
  } else {
    u.tickCnt++;
    if (u.state == 1) {
      if (u.tickCnt == 2) {
        if (!pinHigh) u.state = 0;
      } else if (u.tickCnt >= 4) {
        u.state = 2;
        u.tickCnt = 0;
      }
    } else if (u.state >= 2 && u.state <= 9) {
      if (u.tickCnt == 2) {
        if (!pinHigh) {
          u.shiftReg |= (1U << (u.state - 2));
        }
      } else if (u.tickCnt >= 4) {
        u.state++;
        u.tickCnt = 0;
      }
    } else if (u.state == 10) {
      if (u.tickCnt == 2) {
        uint8_t nextHead = (uint8_t)(u.head + 1);
        if (nextHead != u.tail) {
          u.rxBuf[u.head] = u.shiftReg;
          u.head = nextHead;
        }
        u.state = 0;
      }
    }
  }
}

void onUartTimerISR() {
  uint32_t idr = GPIOA->IDR;
  stepInvUart(tuart1, idr);
  stepInvUart(tuart2, idr);
}

int availableTimerUart(struct TimerInvUart &u) {
  return (uint8_t)(u.head - u.tail);
}

int readTimerUart(struct TimerInvUart &u) {
  if (u.head == u.tail) return -1;
  uint8_t c = u.rxBuf[u.tail];
  u.tail = (uint8_t)(u.tail + 1);
  return c;
}

// ==========================================
// 3. ЗМІННІ ДАНИХ ТА СТАНУ
// ==========================================
TrngPacket mod1 = {0, 0, 0, 0, 0, 0, 0, false, {0}, 0};
TrngPacket mod2 = {0, 0, 0, 0, 0, 0, 0, false, {0}, 0};

String rxBuf1 = "";
String rxBuf2 = "";

unsigned long led1OffTime = 0;
unsigned long led2OffTime = 0;
const unsigned long LED_PULSE_MS = 25;

// Робота з SD-картою
bool sdReady = false;
bool isRecording = false;
File logFile;
char logFileName[16] = "TRNG_00.CSV";
unsigned long loggedRows = 0;

// Екрани та таймери
uint8_t screenMode = 0; // 0: XOR біти та лічильники, 1: INA3221 напруга/струм, 2: Сирі дані / Статус SD
bool backlightOn = true;
unsigned long lastLcdUpdate = 0;
unsigned long lastInaUpdate = 0;
float v1 = 0, i1 = 0, v2 = 0, i2 = 0, v3 = 0, i3 = 0;

// ==========================================
// 4. ФУНКЦІЇ РОБОТИ З INA3221 (I2C)
// ==========================================
int16_t readINA3221Reg(uint8_t reg) {
  Wire.beginTransmission(INA3221_ADDR);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return 0;

  Wire.requestFrom(INA3221_ADDR, (uint8_t)2);
  if (Wire.available() < 2) return 0;
  return (int16_t)((Wire.read() << 8) | Wire.read());
}

void getINA3221Channel(uint8_t ch, float &busVolts, float &currentAmps) {
  uint8_t shuntReg = (ch - 1) * 2 + 1;
  uint8_t busReg   = (ch - 1) * 2 + 2;

  int16_t rawBus   = readINA3221Reg(busReg);
  int16_t rawShunt = readINA3221Reg(shuntReg);

  busVolts = (rawBus >> 3) * 0.008f;
  float shuntMv = (rawShunt >> 3) * 0.04f;
  currentAmps = (shuntMv / 1000.0f) / SHUNT_OHMS;
}

// ==========================================
// 5. ПАРСИНГ ПАКЕТІВ TRNG ("current_bit,diff_ch_1,diff_ch_2,diff_ch_3,diff_ch_4")
// ==========================================
bool parseTrngLine(const String &line, struct TrngPacket &pkt) {
  int c1 = line.indexOf(',');
  int c2 = line.indexOf(',', c1 + 1);
  int c3 = line.indexOf(',', c2 + 1);
  int c4 = line.indexOf(',', c3 + 1);

  if (c1 < 0 || c2 < 0 || c3 < 0 || c4 < 0) return false;

  String bitStr = line.substring(0, c1);
  bitStr.trim();
  if (bitStr != "0" && bitStr != "1") return false;

  pkt.xorBit = bitStr.toInt();
  pkt.ch1    = (int16_t)line.substring(c1 + 1, c2).toInt();
  pkt.ch2    = (int16_t)line.substring(c2 + 1, c3).toInt();
  pkt.ch3    = (int16_t)line.substring(c3 + 1, c4).toInt();
  pkt.ch4    = (int16_t)line.substring(c4 + 1).toInt();

  pkt.totalPackets++;
  pkt.hasNewData = true;
  return true;
}

// ==========================================
// 6. РОБОТА З SD-КАРТОЮ (ЗАПИС УСІХ 8 КАНАЛІВ + 2 XOR_BIT + V/I)
// ==========================================
bool initSDCard() {
  if (uartTimer) uartTimer->pause();

  pinMode(PIN_SD_CS, OUTPUT);
  digitalWrite(PIN_SD_CS, HIGH);
  SPI.setMISO(PA6);
  SPI.setMOSI(PA7);
  SPI.setSCLK(PA5);
  SPI.begin();
  delay(30);
  sdReady = SD.begin(PIN_SD_CS);

  if (uartTimer) uartTimer->resume();
  return sdReady;
}

bool startNewLogFile() {
  if (!sdReady) {
    if (!initSDCard()) return false;
  }

  if (uartTimer) uartTimer->pause();
  bool opened = false;
  for (int i = 0; i < 100; i++) {
    snprintf(logFileName, sizeof(logFileName), "TRNG_%02d.CSV", i);
    if (!SD.exists(logFileName)) {
      logFile = SD.open(logFileName, FILE_WRITE);
      if (logFile) {
        logFile.println("time_ms,m1_xor_bit,m1_ch1,m1_ch2,m1_ch3,m1_ch4,m2_xor_bit,m2_ch1,m2_ch2,m2_ch3,m2_ch4,V1,I1,V2,I2");
        logFile.flush();
        loggedRows = 0;
        opened = true;
        break;
      }
    }
  }
  if (uartTimer) uartTimer->resume();
  return opened;
}

void logCombinedRowToSD() {
  if (!isRecording || !logFile) return;

  // Записуємо об'єднаний рядок: час, 2 XOR-біти, всі 8 каналів АЦП та напругу/струм обох каналів живлення
  logFile.print(millis());
  logFile.print(',');
  logFile.print(mod1.xorBit);
  logFile.print(',');
  logFile.print(mod1.ch1);
  logFile.print(',');
  logFile.print(mod1.ch2);
  logFile.print(',');
  logFile.print(mod1.ch3);
  logFile.print(',');
  logFile.print(mod1.ch4);
  logFile.print(',');
  logFile.print(mod2.xorBit);
  logFile.print(',');
  logFile.print(mod2.ch1);
  logFile.print(',');
  logFile.print(mod2.ch2);
  logFile.print(',');
  logFile.print(mod2.ch3);
  logFile.print(',');
  logFile.print(mod2.ch4);
  logFile.print(',');
  logFile.print(v1, 2);
  logFile.print(',');
  logFile.print(i1, 3);
  logFile.print(',');
  logFile.print(v2, 2);
  logFile.print(',');
  logFile.println(i2, 3);

  mod1.hasNewData = false;
  mod2.hasNewData = false;

  loggedRows++;
  if (loggedRows % 50 == 0) {
    logFile.flush();
  }
}

// ==========================================
// 7. ОПИТУВАННЯ БУФЕРІВ ОБОХ МОДУЛІВ
// ==========================================
void pushRawPreview(struct TrngPacket &pkt, char c) {
  char printable = (c >= 32 && c <= 126) ? c : '.';
  if (pkt.previewIdx < 13) {
    pkt.rawPreview[pkt.previewIdx++] = printable;
    pkt.rawPreview[pkt.previewIdx] = '\0';
  } else {
    for (int i = 0; i < 12; i++) pkt.rawPreview[i] = pkt.rawPreview[i + 1];
    pkt.rawPreview[12] = printable;
    pkt.rawPreview[13] = '\0';
  }
}

void pollUarts(unsigned long now) {
  // Модуль №1 (PA10)
  while (availableTimerUart(tuart1) > 0) {
    char c = (char)readTimerUart(tuart1);
    mod1.rawBytes++;
    pushRawPreview(mod1, c);

    if (c == '\n' || c == '\r') {
      rxBuf1.trim();
      if (rxBuf1.length() > 0 && parseTrngLine(rxBuf1, mod1)) {
        digitalWrite(LED_MOD1, HIGH);
        led1OffTime = now + LED_PULSE_MS;
      }
      rxBuf1 = "";
    } else if (rxBuf1.length() < 64) {
      rxBuf1 += c;
    }
  }

  // Модуль №2 (PA3)
  while (availableTimerUart(tuart2) > 0) {
    char c = (char)readTimerUart(tuart2);
    mod2.rawBytes++;
    pushRawPreview(mod2, c);

    if (c == '\n' || c == '\r') {
      rxBuf2.trim();
      if (rxBuf2.length() > 0 && parseTrngLine(rxBuf2, mod2)) {
        digitalWrite(LED_MOD2, HIGH);
        led2OffTime = now + LED_PULSE_MS;
      }
      rxBuf2 = "";
    } else if (rxBuf2.length() < 64) {
      rxBuf2 += c;
    }
  }

  // Пишемо рядок у CSV, коли обидва модулі оновили дані (або хоча б один, якщо другий відключений)
  if (mod1.hasNewData && mod2.hasNewData) {
    logCombinedRowToSD();
  }
}

void updateLeds(unsigned long now) {
  if (digitalRead(LED_MOD1) == HIGH && now >= led1OffTime) {
    digitalWrite(LED_MOD1, LOW);
  }
  if (digitalRead(LED_MOD2) == HIGH && now >= led2OffTime) {
    digitalWrite(LED_MOD2, LOW);
  }
  digitalWrite(LED_REC, isRecording ? HIGH : LOW);
}

// ==========================================
// 8. ОБРОБКА 3 КНОПОК (PB12, PB13, PB14)
// ==========================================
void handleButtons(unsigned long now) {
  for (int i = 0; i < 3; i++) {
    bool currentState = digitalRead(BTN_PINS[i]);
    if (lastBtnState[i] == HIGH && currentState == LOW && (now - lastBtnTime[i] > 180)) {
      lastBtnTime[i] = now;

      if (i == 0) { // PB12: СТАРТ / СТОП запису на SD
        if (!isRecording) {
          if (startNewLogFile()) {
            isRecording = true;
            lcd.setCursor(0, 1);
            lcd.print("REC STARTED!    ");
          } else {
            lcd.setCursor(0, 1);
            lcd.print("SD REC ERROR!   ");
          }
        } else {
          isRecording = false;
          if (logFile) {
            logFile.flush();
            logFile.close();
          }
          lcd.setCursor(0, 1);
          lcd.print("REC STOPPED!    ");
        }
        lastLcdUpdate = now;
      }
      else if (i == 1) { // PB13: Перемикання екранів (0 -> 1 -> 2)
        screenMode = (screenMode + 1) % 3;
        lcd.clear();
        lastLcdUpdate = 0;
      }
      else if (i == 2) { // PB14: Підсвітка дисплея
        backlightOn = !backlightOn;
        if (backlightOn) lcd.backlight();
        else lcd.noBacklight();
      }
    }
    lastBtnState[i] = currentState;
  }
}

// ==========================================
// 9. SETUP & LOOP
// ==========================================
void setup() {
  pinMode(LED_MOD1, OUTPUT);
  pinMode(LED_MOD2, OUTPUT);
  pinMode(LED_REC, OUTPUT);
  digitalWrite(LED_MOD1, LOW);
  digitalWrite(LED_MOD2, LOW);
  digitalWrite(LED_REC, LOW);

  for (int i = 0; i < 3; i++) {
    pinMode(BTN_PINS[i], INPUT_PULLUP);
  }

  pinMode(PIN_RX1, INPUT);
  pinMode(PIN_RX2, INPUT);

  Wire.setSDA(PB7);
  Wire.setSCL(PB6);
  Wire.begin();

  lcd.init();
  lcd.backlight();
  lcd.setCursor(0, 0);
  lcd.print("TRNG Central STM");
  lcd.setCursor(0, 1);
  lcd.print("Init SD...      ");

  if (initSDCard()) {
    lcd.setCursor(0, 1);
    lcd.print("SD Card: OK     ");
  } else {
    lcd.setCursor(0, 1);
    lcd.print("NO SD CARD!     ");
  }
  delay(1000);
  lcd.clear();

  uartTimer = new HardwareTimer(TIM2);
  uartTimer->setOverflow(76800, HERTZ_FORMAT);
  uartTimer->attachInterrupt(onUartTimerISR);
  uartTimer->resume();
}

void loop() {
  unsigned long now = millis();

  pollUarts(now);
  updateLeds(now);
  handleButtons(now);

  // Опитуємо INA3221 кожні 500 мс (Канал 1 -> M1, Канал 3 -> M2)
  if (now - lastInaUpdate >= 500) {
    lastInaUpdate = now;
    getINA3221Channel(1, v1, i1);
    getINA3221Channel(3, v2, i2);
    getINA3221Channel(2, v3, i3);
    handleButtons(millis());
  }

  // Оновлюємо дисплей кожні 450 мс
  if (now - lastLcdUpdate >= 450) {
    lastLcdUpdate = now;

    if (screenMode == 0) {
      lcd.setCursor(0, 0);
      lcd.print("M1:");
      lcd.print(mod1.xorBit);
      lcd.print(" N:");
      lcd.print(mod1.totalPackets);
      lcd.print("      ");

      lcd.setCursor(0, 1);
      lcd.print("M2:");
      lcd.print(mod2.xorBit);
      lcd.print(" N:");
      lcd.print(mod2.totalPackets);
      lcd.print("      ");
    }
    else if (screenMode == 1) {
      lcd.setCursor(0, 0);
      lcd.print("1:");
      lcd.print(v1, 1);
      lcd.print("V ");
      lcd.print(i1, 2);
      lcd.print("A    ");

      lcd.setCursor(0, 1);
      lcd.print("2:");
      lcd.print(v2, 1);
      lcd.print("V ");
      lcd.print(i2, 2);
      lcd.print("A    ");
    }
    else if (screenMode == 2) {
      lcd.setCursor(0, 0);
      if (isRecording) {
        lcd.print("REC ");
        lcd.print(logFileName);
      } else {
        lcd.print("1:");
        if (mod1.rawBytes > 0) {
          lcd.print(mod1.rawPreview);
        } else {
          lcd.print(sdReady ? "SD OK (0B)" : "NO SD (0B)");
        }
        lcd.print("    ");
      }

      lcd.setCursor(0, 1);
      if (mod2.rawBytes > 0 && !isRecording) {
        lcd.print("2:");
        lcd.print(mod2.rawPreview);
        lcd.print("    ");
      } else {
        lcd.print("Rows: ");
        lcd.print(loggedRows);
        lcd.print("        ");
      }
    }
  }
}