import speech_recognition as sr


def get_voice_input():

    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:

            print("Listening... Please speak clearly.")

            recognizer.adjust_for_ambient_noise(source, duration=0.5)

            audio = recognizer.listen(source, timeout=5, phrase_time_limit=8)

        text = recognizer.recognize_google(audio)

        return text.lower()

    except sr.WaitTimeoutError:
        return "No speech detected"

    except sr.UnknownValueError:
        return "Could not understand audio"

    except sr.RequestError:
        return "Speech service unavailable"

    except Exception as e:
        return f"Error: {str(e)}"