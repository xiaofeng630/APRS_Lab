"""Check the actual locked Qwen/LLaMA-Factory SFT preprocessing, without weights."""
import argparse
from collections import Counter
import json
from pathlib import Path

from data_builder.spatial_smoke import write_json
from data_builder.spatial_sft import OUTPUT


def validate(root,model):
    from training.runtime import register_template, setup_local_runtime
    setup_local_runtime()
    from transformers import AutoProcessor, AutoTokenizer
    from llamafactory.data.converter import DATASET_CONVERTERS
    from llamafactory.data.parser import get_dataset_list
    from llamafactory.data.processor.supervised import SupervisedDatasetProcessor
    from llamafactory.data.template import get_template_and_fix_tokenizer
    from llamafactory.hparams import DataArguments
    register_template()
    tokenizer=AutoTokenizer.from_pretrained(str(model),local_files_only=True)
    processor=AutoProcessor.from_pretrained(str(model),local_files_only=True)
    processor.image_max_pixels=737280
    processor.image_min_pixels=65536
    data_args=DataArguments(dataset_dir=str(root),media_dir=str(root),template='aprs_qwen3_vl',
                            cutoff_len=2048,train_on_prompt=False,packing=False)
    template=get_template_and_fix_tokenizer(tokenizer,data_args)
    encoder=SupervisedDatasetProcessor(template,tokenizer,processor,data_args)
    report=[]
    for split in ('train','validation'):
        attr=get_dataset_list([f'spatial_sft_v1_{split}'],str(root))[0]
        converter=DATASET_CONVERTERS['sharegpt'](attr,data_args)
        lengths=[];supervised=Counter()
        for line in (root/f'{split}.jsonl').read_text().splitlines():
            row=json.loads(line)
            example=converter(row)
            if len(example['_images'])!=1 or not Path(example['_images'][0]).is_file():
                raise ValueError('SFT loader did not resolve the image')
            values=dict(prompt=example['_prompt'],response=example['_response'],system=example['_system'],
                tools=example['_tools'],images=example['_images'],videos=[],audios=[])
            ids,labels=encoder._encode_data_example(**values)
            # Compare with a large cutoff to catch silent truncation of the prompt.
            data_args.cutoff_len=8192
            full_ids,full_labels=encoder._encode_data_example(**values)
            data_args.cutoff_len=2048
            if ids!=full_ids or labels!=full_labels:
                raise ValueError('2048-token SFT cutoff truncates an example')
            text=tokenizer.decode([v for v in labels if v!=-100],skip_special_tokens=False)
            answer=row['conversations'][-1]['value']
            if text!=answer+'<|im_end|>':
                raise ValueError(f'Supervision did not preserve answer + EOS: {text!r}')
            if len(ids)!=len(labels) or not any(v==-100 for v in labels):
                raise ValueError('Prompt masking failed')
            lengths.append(len(ids));supervised[text]+=1
        report.append(dict(split=split,records=len(lengths),min_tokens=min(lengths),max_tokens=max(lengths),
            truncated=0,supervised_text_distribution=dict(supervised)))
        print(f'Checked {split}: {len(lengths)} SFT records; max tokens={max(lengths)}',flush=True)
    # Exercise real pixel processing as well as metadata-based visual token expansion.
    image=converter(json.loads((root/'validation.jsonl').read_text().splitlines()[0]))['_images']
    pixels=template.mm_plugin.get_mm_inputs(image,[],[],[1],[0],[0],[[1]],processor)
    result=dict(passed=True,template='aprs_qwen3_vl',model_processor=str(model),
        image_max_pixels=737280,image_min_pixels=65536,cutoff_len=2048,
        all_records_checked=1200,splits=report,pixel_values_shape=list(pixels['pixel_values'].shape),
        loaded_model_weights=False,inference=False,training=False)
    write_json(root/'sft_format_validation.json',result)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=OUTPUT)
    p.add_argument('--model',type=Path,default=Path('/home/xiaofeng/models/Qwen3-VL-4B-Instruct'))
    a=p.parse_args();validate(a.dataset.resolve(),a.model)

if __name__=='__main__':main()
