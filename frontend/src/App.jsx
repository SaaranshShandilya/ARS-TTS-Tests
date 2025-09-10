import { useEffect, useState, useRef } from 'react';
import Select from 'react-select'
import axios from 'axios'

const App = () => {
  const [asrModel, setAsrModel] = useState("")
  const [ttsModel, setTtsModel] = useState("")
  const [isRecording, setIsRecording] = useState(false);
  const [audioBlob, setAudioBlob] = useState(null)
  const [transcription, setTranscription] = useState("")
  const [hindiTranslatedText, setHindiTranslatedText] = useState("")
  const [recordedAudioUrl, setRecordedAudioUrl] = useState(null);
  const [hindiAudio, setHindiAudio] = useState(null)
  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const [status, setStatus] = useState("Submit")
  const server_API = "http://127.0.0.1:8000"

  const handleSubmit = ()=>{
    const data = new FormData()
    setStatus("Transcribing....")
    console.log(audioBlob)
    data.append("file", audioBlob, "audio.webm")
    data.append("model_id", asrModel)
    axios.post(`${server_API}/transcribe`, data)
    .then((res)=>{
      console.log(res)
      setTranscription(res.data.transcription)
      setHindiTranslatedText(res.data.translation)
      setStatus("Creating TTS file...")
      axios.post(`${server_API}/tts`,{"hindi":res.data.translation, "model_id":ttsModel}, {
        responseType: "blob", // very important!
      })
      .then((res)=>{
        console.log(res.data)
        setStatus("Submit")
        console.log(URL.createObjectURL(res.data))
        setHindiAudio(URL.createObjectURL(res.data));

      })
    })
    .catch((err)=>{
      console.log(err)
    })
  }
  const audioRef = useRef()

  useEffect(() => {
    if (hindiAudio && audioRef.current) {
      audioRef.current.load();   // reload new src
      // Optional: autoplay
      audioRef.current.play().catch(() => {});
    }
  }, [hindiAudio]);

  const startRecording = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaRecorderRef.current = new MediaRecorder(stream);
      audioChunksRef.current = [];

      mediaRecorderRef.current.ondataavailable = (event) => {
        audioChunksRef.current.push(event.data);
      };

      mediaRecorderRef.current.onstop = () => {
        const audioBlob = new Blob(audioChunksRef.current, { type: 'audio/webm' });
        setAudioBlob(audioBlob)
        const audioUrl = URL.createObjectURL(audioBlob);
        setRecordedAudioUrl(audioUrl);
        stream.getTracks().forEach(track => track.stop()); // Stop microphone access
      };

      mediaRecorderRef.current.start();
      setIsRecording(true);
    } catch (error) {
      console.error('Error accessing microphone:', error);
    }
  };

  const stopRecording = () => {
    if (mediaRecorderRef.current && isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
    }
  };

  const asrOptions = [
    {label:"Whisper-tiny", value:"wt"},
    {label:"Facebook s2t small", value:"fb-small"},
    {label:"Whisper-small", value:"ws"},
    {label:"Whisper-base", value:"base"},
  ]

  const ttsOptions = [
    {label:"Facebook-mms-tts-hin", value:"fb"},
    {label:"Ai4Bharat", value:"ai4b"},
    {label:"Indri 24KHz", value:"indri"},
    {label:"Veena", value:"fb"}
  ]

  return (
  <div className="min-h-screen text-white bg-slate-900">
    <p className="text-white text-4xl text-center py-10 font-semibold">Offline Speech to Speech translation system</p>
    <p className="text-white text-center">By: Saaransh Shandilya</p>
    <p className="text-center">Email: saaransh.shandilya@iitgn.ac.in</p>
    <p className="text-center">Roll no.: 25210109</p>
    <div className="flex items-center mt-5 justify-evenly w-full">
      <div className="w-1/3">
        <p>Choose ASR model</p>
        <Select
        options={asrOptions}
        onChange={(option)=>{
          setAsrModel(option.value)
        }}
        className="text-black"
        >
          
        </Select>
      </div>

      <div className="w-1/3">
        <p>Choose TTS model</p>
        <Select
        options={ttsOptions}
        className="text-black"
        onChange={(option)=>{
          setTtsModel(option.value)
        }}
        >
          
        </Select>
      </div>
    </div>
    <div className="text-white my-10 mx-40">
      <p>Record your voice</p>
      <div>
      <button onClick={isRecording ? stopRecording : startRecording}>
        {isRecording ? 'Stop Recording' : 'Start Recording'}
      </button>
      {recordedAudioUrl && (
        <audio controls src={recordedAudioUrl} />
      )}
    </div>
    {
      recordedAudioUrl &&
      <div className="text-center">
        <button 
        onClick={()=>{handleSubmit()}}
        className="bg-green-600 text-center px-5 py-2 rounded-lg text-white cursor-pointer">
          <p>{status}</p>
        </button>
      </div>
    }
    </div>
    <div className="flex items-center space-x-2 px-20 w-full">
      <div className="w-1/2">
        <p>Transcribed Text</p>
        <textarea  value={transcription} contentEditable={false} className="text-white outline-none w-full border-white border rounded-lg p-2 " rows="4"></textarea>
      </div>
      <div className="w-1/2">
        <p>Translated Text</p>
        <textarea value={hindiTranslatedText} contentEditable={false} className="text-white w-full outline-none border-white border rounded-lg p-2 " rows="4"></textarea>
      </div>
    </div>
    {
      hindiAudio &&
      <div>
        <p>Hindi Audio:</p>
        <audio controls ref={audioRef}>
            <source src={hindiAudio}  type="audio/wav" />
        </audio>
      </div>
    }
    <div className="mx-20">
      <p className="text-center mt-10">Stats for each model:</p>
    </div>
  </div>
  );
};

export default App;
