void setup() {
  pinMode(PC13, OUTPUT);
  pinMode(PB12, OUTPUT);
  pinMode(PA0,  OUTPUT);
}
void loop() {
  digitalWrite(PC13, HIGH); digitalWrite(PB12, HIGH); digitalWrite(PA0, HIGH);
  delay(2000);
  digitalWrite(PC13, LOW);  digitalWrite(PB12, LOW);  digitalWrite(PA0, LOW);
  delay(2000);
}