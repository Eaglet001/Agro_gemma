# tts_test.py
import pyttsx3

def speak(text):
    engine = pyttsx3.init()
    engine.setProperty('rate', 150)  # Words per minute
    engine.setProperty('volume', 1.0)  # Max volume
    voices = engine.getProperty('voices')
    
    # Optional: change voice if needed
    engine.setProperty('voice', voices[0].id)  # voices[1] for female (if available)
    
    engine.say(text)
    engine.runAndWait()

if __name__ == "__main__":
    speak("Hello Farmer, I am agrogemma your AI farm assistance")
