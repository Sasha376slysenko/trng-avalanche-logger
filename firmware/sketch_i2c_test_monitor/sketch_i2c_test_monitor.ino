#include <Wire.h>

void setup() {
  pinMode(PC13, OUTPUT);
  digitalWrite(PC13, HIGH);          // світлодіод вимкнений
  Wire.setSDA(PB9); Wire.setSCL(PB8);
  Wire.begin();
}

void loop() {
  uint8_t found = 0;
  for (uint8_t a = 1; a < 127; a++) {
    Wire.beginTransmission(a);
    if (Wire.endTransmission() == 0) found++;
  }
  for (uint8_t i = 0; i < found; i++) {
    digitalWrite(PC13, LOW);  delay(200);
    digitalWrite(PC13, HIGH); delay(300);
  }
  delay(2000);
}