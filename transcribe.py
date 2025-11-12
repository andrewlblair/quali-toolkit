import whisperx
import gc 
import time
import torch
import os
from dotenv import load_dotenv
from whisperx.utils import get_writer

load_dotenv()
HF_TOKEN = os.getenv('HF_TOKEN')

def get_file_names_in_directory(directory_path):
    # Check if the provided path is a directory
    if not os.path.isdir(directory_path):
        return []

    file_names = []
    for filename in os.listdir(directory_path):
        # Check if the item is a file (not a directory)
        if os.path.isfile(os.path.join(directory_path, filename)):
            file_names.append(filename)

    return file_names

# Example usage:

dir = "recordings/"
filenames = get_file_names_in_directory(dir)


print(filenames)
filenames.remove('.placeholder')
print(filenames)
#time.sleep(23)
device = "cuda" if torch.cuda.is_available() else "cpu" 
batch_size = 16 # reduce if low on GPU mem
compute_type = "float16" # change to "int8" if low on GPU mem (may reduce accuracy)

# 1. Transcribe with original whisper (batched)


#filenames=[filenames[0]]
# save model to local path (optional)
# model_dir = "/path/"
# model = whisperx.load_model("large-v2", device, compute_type=compute_type, download_root=model_dir)




for af in filenames:
    model = whisperx.load_model("large-v3-turbo", device, compute_type=compute_type)
    audio = whisperx.load_audio(dir + af)
    result = model.transcribe(audio, batch_size=batch_size)
    print(result["segments"]) # before alignment

    # delete model if low on GPU resources
    # import gc; gc.collect(); torch.cuda.empty_cache(); del model
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    del model

    # 2. Align whisper output
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    aligned_result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    #print(result["segments"]) # after alignment

    # delete model if low on GPU resources
    # import gc; gc.collect(); torch.cuda.empty_cache(); del model_a
    # delete model if low on GPU resources
    import gc

    gc.collect()
    torch.cuda.empty_cache()
    del model_a

    # 3. Assign speaker labels
    diarize_model = whisperx.DiarizationPipeline(use_auth_token=HF_TOKEN, device=device)

    # add min/max number of speakers if known
    diarize_segments = diarize_model(audio)
    # diarize_model(audio, min_speakers=min_speakers, max_speakers=max_speakers)

    diarize_result = whisperx.assign_word_speakers(diarize_segments, aligned_result)
    print(diarize_segments)
    print(result["segments"]) # segments are now assigned speaker IDs

        # Save as a VTT file
    diarize_result["language"] = result["language"]
    vtt_writer = get_writer("txt", dir)
    vtt_writer(
        diarize_result,
        dir + af,
        {"max_line_width": None, "max_line_count": None, "highlight_words": False},
    )

    import gc

    gc.collect()
    torch.cuda.empty_cache()
    del diarize_model
    


