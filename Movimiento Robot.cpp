#include <Arduino.h>
#include <AccelStepper.h>
#include <ESP32Servo.h>

struct ObjectData {
    int shape;
    float x_cm;
    float y_cm;
};

#define MAX_OBJECTS 10
ObjectData detectedObjects[MAX_OBJECTS];
int objectCount = 0;

struct LastData {
    ObjectData objects[MAX_OBJECTS];
    int count = 0;
};
LastData lastReceivedData;

bool newDataAvailable = false;
bool initialAlignDone = false;

const long BAUD_RATE = 115200;


#define M1_STEP_PIN 23
#define M1_DIR_PIN  22
#define M1_ENA_PIN  21

#define M2_STEP_PIN 19
#define M2_DIR_PIN  18
#define M2_ENA_PIN   5

#define SERVO_PIN   26
#define ELECTRO_PIN 25

AccelStepper stepperBase(AccelStepper::DRIVER, M1_STEP_PIN, M1_DIR_PIN);
AccelStepper stepperZ(AccelStepper::DRIVER, M2_STEP_PIN, M2_DIR_PIN);
Servo servoTheta2;


const int   MOTOR_FULL_STEP   = 200;
const int   MICROSTEP         = 4;
const float STEPS_PER_REV     = MOTOR_FULL_STEP * MICROSTEP;

const float POLEA_RELACION      = 4.0f;
const float STEPS_PER_REV_EJE1  = STEPS_PER_REV * POLEA_RELACION;
const float STEPS_PER_DEGREE_M1 = STEPS_PER_REV_EJE1 / 360.0f;

const float LEAD_MM        = 8.0f;
const float STEPS_PER_MM_Z = STEPS_PER_REV / LEAD_MM;


const float BASE_OFFSET_DEG  = 90.0f;
const float HOME_THETA1_CART = 0.0f;
const float HOME_THETA2_CART = 0.0f;
float PICK_Z_MM = 92.0f;



constexpr float GRID_CM = 2.0f;
constexpr uint8_t N = 12;

struct CeldaTheta {
    int16_t t1;
    int16_t t2;
};
const CeldaTheta tablaTheta[N][N] = {
  { { 95,130},{ 86,135},{ 70,150},{ 55,155},{ 40,160},{ 10,170},{  0,170},{ -20,170},{ -10,155},{ -10,145},{ -15,135},{ -20,130} },
  { { 85,125},{ 79,129},{ 71,137},{ 57,142},{ 46,150},{ 35,150},{ 24,140},{ 13,149},{  5,145},{ -5,140},{ -13,134},{ -13,128} },
  { { 85,116},{ 76,120},{ 67,130},{ 58,132},{ 49,137},{ 40,138},{ 27,137},{ 20,137},{ 15,136},{  8,131},{  -2,125},{ -5,120} },
  { { 79,105},{ 71,114},{ 64,117},{ 55,123},{ 49,126},{ 41,127},{ 30,125},{ 25,125},{ 18,123},{ 12,120},{  4,114},{  -3,110} },
  { { 75,94 },{ 69,105},{ 61,110},{ 54,113},{ 47,115},{ 40,120},{ 33,116},{ 26,114},{ 20,112},{ 12,108},{  6,106},{  1,100} },
  { { 67,90 },{ 63,94 },{ 57,96 },{ 51,100},{ 47,102},{ 40,105},{ 32,105},{ 25,103},{ 20,100},{ 13,99 },{  7,95 },{  1,88 } },
  { { 60,73 },{ 57,84 },{ 53,86 },{ 48,91 },{ 43,90 },{ 37,95 },{ 35,95 },{ 25,90 },{ 20,90 },{ 14,87 },{  7,83 },{  0,78 } },
  { { 57,62 },{ 50,70 },{ 47,75 },{ 45,79 },{ 39,78 },{ 34,80 },{ 30,82 },{ 25,80 },{ 17,80 },{ 12,78 },{  5,72 },{  0,65 } },
  { { 50,50 },{ 43,52 },{ 42,57 },{ 41,62 },{ 34,64 },{ 30,64 },{ 24,64 },{ 18,64 },{ 15,64 },{  8,62 },{  2,60 },{  -6,55 } },
  { { 40,30 },{ 32,40 },{ 35,42 },{ 33,48 },{ 28,50 },{ 24,52 },{ 21,52 },{ 15,52 },{ 10,50 },{  5,48 },{  0,42 },{ -8,40 } },
  { {127,127},{ 20,0  },{ 20,5  },{ 20,20 },{ 15,25 },{ 10,30 },{ 12,32 },{  7,32 },{  0,24 },{  -4,25 },{ -22,0  },{127,127} },
  { {127,127},{127,127},{127,127},{127,127},{ 10,10 },{  1,0  },{  0,0  },{  6,0  },{127,127},{127,127},{127,127},{127,127} }
};
void parseData(String data);
void processObjects();
bool resolverPorCondicionales(float x, float y, int shape, float *theta1_cart, float *theta2_cart);
void moveBaseToDeg(float deg);
void moveZRelativeMm(float delta_mm);
void activateMagnet();
void deactivateMagnet();
void setTheta2JointAngle(float theta2_robot_deg);

void setup() {
    Serial.begin(BAUD_RATE);
    Serial.println("ESP32 listo. Esperando 'S'...");

    pinMode(M1_ENA_PIN, OUTPUT);
    digitalWrite(M1_ENA_PIN, LOW);
    stepperBase.setMaxSpeed(1500);
    stepperBase.setAcceleration(800);
    stepperBase.setCurrentPosition(0);

    pinMode(M2_ENA_PIN, OUTPUT);
    digitalWrite(M2_ENA_PIN, LOW);
    stepperZ.setMaxSpeed(1200);
    stepperZ.setAcceleration(600);
    stepperZ.setCurrentPosition(0);

    ESP32PWM::allocateTimer(0);
    servoTheta2.setPeriodHertz(50);
    servoTheta2.attach(SERVO_PIN, 500, 2500);
    setTheta2JointAngle(HOME_THETA2_CART);

    pinMode(ELECTRO_PIN, OUTPUT);
    digitalWrite(ELECTRO_PIN, LOW);

    while (Serial.read() != 'S') delay(10);

    Serial.println("R");
}

void loop() {

    if (Serial.available()) {
        String incomingData = Serial.readStringUntil('\n');
        incomingData.trim();

        if (incomingData.length()) {
            parseData(incomingData);
            lastReceivedData.count = objectCount;
            for (int i = 0; i < objectCount; i++)
                lastReceivedData.objects[i] = detectedObjects[i];
            newDataAvailable = true;
        }
    }

    if (newDataAvailable) {

        if (!initialAlignDone) {
            moveBaseToDeg(BASE_OFFSET_DEG);
            initialAlignDone = true;
        }

        processObjects();
        newDataAvailable = false;
    }
}

bool resolverPorCondicionales(float x, float y, int,
                              float *theta1_cart, float *theta2_cart)
{
    uint8_t ix = (uint8_t)(x / GRID_CM);
    ix = constrain(ix, 0, N - 1);

    if (y < -12) y = -12;
    if (y > 12) y = 11.99;

    uint8_t iy = (uint8_t)((12 - y) / GRID_CM);
    iy = constrain(iy, 0, N - 1);

    const CeldaTheta &c = tablaTheta[ix][iy];
    if (c.t1 == 127) return false;

    *theta1_cart = c.t1+5;
    *theta2_cart = c.t2;
    return true;
}

void moveBaseToDeg(float deg) {
    long steps = round(deg * STEPS_PER_DEGREE_M1);
    stepperBase.moveTo(steps);
    while(stepperBase.distanceToGo() != 0) stepperBase.run();
}

void moveZRelativeMm(float delta_mm) {
    long steps = round(delta_mm * STEPS_PER_MM_Z);
    stepperZ.moveTo(stepperZ.currentPosition() + steps);
    while(stepperZ.distanceToGo() != 0) stepperZ.run();
}
void activateMagnet()   { digitalWrite(ELECTRO_PIN, HIGH); }
void deactivateMagnet() { digitalWrite(ELECTRO_PIN, LOW); }

void setTheta2JointAngle(float theta2_robot_deg) {
    float servo_deg = theta2_robot_deg;
    if (servo_deg < 0) servo_deg = 0;
    if (servo_deg > 180) servo_deg = 180;
    servoTheta2.write((int)servo_deg);
}


void processObjects() {
    for (int i = 0; i < lastReceivedData.count; i++) {
        float t1, t2;
        if (!resolverPorCondicionales(lastReceivedData.objects[i].x_cm,
                                      lastReceivedData.objects[i].y_cm,
                                      lastReceivedData.objects[i].shape,
                                      &t1, &t2)) continue;

        moveBaseToDeg(t1 + BASE_OFFSET_DEG);
        setTheta2JointAngle(t2);
        delay(100);

        moveZRelativeMm(PICK_Z_MM);
        activateMagnet();
        delay(100);
        moveZRelativeMm(-PICK_Z_MM);

        moveBaseToDeg(HOME_THETA1_CART + BASE_OFFSET_DEG);
        setTheta2JointAngle(HOME_THETA2_CART);

        float targetTheta1_cart = (lastReceivedData.objects[i].shape == 0) ? 
                                   HOME_THETA1_CART + 40 : HOME_THETA1_CART - 40;
        moveBaseToDeg(targetTheta1_cart + BASE_OFFSET_DEG);

        moveZRelativeMm(PICK_Z_MM);
        deactivateMagnet();
        delay(100);
        moveZRelativeMm(-PICK_Z_MM);

        moveBaseToDeg(HOME_THETA1_CART + BASE_OFFSET_DEG);
        setTheta2JointAngle(HOME_THETA2_CART);

    }
}

void parseData(String data) {
    objectCount = 0;
    int startIndex = 0;

    while (startIndex < data.length() && objectCount < MAX_OBJECTS) {
        int endIndex = data.indexOf(';', startIndex);
        String objectString;

        if (endIndex == -1) {
            objectString = data.substring(startIndex);
            startIndex = data.length();
        } else {
            objectString = data.substring(startIndex, endIndex);
            startIndex = endIndex + 1;
        }

        objectString.trim();
        objectString.replace("[", "");
        objectString.replace("]", "");

        if (objectString.length() == 0) continue;

        int comma1 = objectString.indexOf(',');
        if (comma1 != -1) {
            int comma2 = objectString.indexOf(',', comma1 + 1);
            if (comma2 != -1) {
                detectedObjects[objectCount].shape =
                    objectString.substring(0, comma1).toInt();

                detectedObjects[objectCount].x_cm =
                    objectString.substring(comma1 + 1, comma2).toFloat();

                detectedObjects[objectCount].y_cm =
                    objectString.substring(comma2 + 1).toFloat();

                objectCount++;
            }
        }
    }
}