# 《当代离谱人类图鉴》— A100-80GB 导演分镜与制作圣经

> **算力隔离**：严格仅使用 **Colab Tab 2 (`NVIDIA A100-SXM4-80GB` + `/mnt/local-scratch` NVMe)**，零触碰 G4。
> **画质标准**：
> - **角色与关键帧剧照**：`Comfy-Org/MOSS-Image` (`moss_image_sft_bf16.safetensors` + `qwen3.5_9b_bf16.safetensors` + `flux2-vae.safetensors`) + `lodestones/MOSS-Image-SFT-8-steps-dmd/lora_latest.safetensors` (`strength=0.7`), **`steps=12`**, `CFG=1.0`, `1280x704` (16:9 电影宽银幕，32 倍数)。
> - **全模态带原声视频**：`Comfy-Org/MiniMax-H3` (`minimax_h3_fl2va_pruned_bf16.safetensors` + `qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` + `video_vae_fp16` + `audio_vae_fp32`) + `minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors` (`steps=8`, `864x480`, `24fps`, `148 frames` ≈ 6.17s/镜)，使用官方 `<d>[Chinese] ... </d>` 原生中文口型台词 + `[Overall Soundscape]` 喜剧拟音 + `[Non-Diegetic Music]` 包袱配乐。

---

## 第一集：《老板说“就改最后一版”》

### Shot 1A — 主演「阿杰」（12步 MOSS 剧照）
- **文件**：`cast_ep1_s1_ajie.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Sony A7RV 50mm f/1.4 natural dim late-night office desk lamp lighting, shallow depth of field. An exhausted 26-year-old East Asian male software engineer with messy black hair, subtle dark under-eye circles, light stubble, wearing a rumpled blue plaid button-down shirt, sitting at a cluttered desk at 2 AM surrounded by three crushed red energy drink cans and sticky notes, his hands hovering triumphantly over a glowing laptop keyboard while looking up with a relieved exhausted half-smile. Genuine human East Asian skin micro-texture with fine natural pores, realistic warm desk lamp glow and cool laptop screen reflection on his face, subtle film grain, strictly NOT 3D CG, NOT CGI, NOT anime, NOT digital painting.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action deadpan Chinese workplace comedy, authentic late-night office lighting.

  [Integrated Multimodal Description]
  The camera pushes in with small amplitude at slow speed toward the exhausted young programmer (S1) at his glowing laptop. (S1) exhales a long shaky sigh of pure relief, dramatically hits the Enter key with his index finger, leans back slightly, and smiles tiredly toward the camera while speaking with cracking excitement, <d>[Chinese] 终于搞定了！这是第十八版，也是我这辈子最后一版！ </d> His shoulders drop in complete victory as he raises both hands weakly.

  [Overall Soundscape]
  Quiet late-night office air conditioner hum, a loud crisp mechanical keyboard Enter key clack, a deep relieved exhale, and subtle distant clock ticking.

  [Non-Diegetic Music]
  A warm, triumphant, hopeful acoustic guitar and gentle harp swell that builds toward victory.
  ```

### Shot 1B — 主演「王总」（12步 MOSS 剧照）
- **文件**：`cast_ep1_s2_boss.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Leica Q3 28mm office fluorescent and warm corridor lighting. A sleek 42-year-old East Asian male corporate boss with neatly slicked-back hair, thin gold-rimmed glasses, wearing a tailored dark navy suit and crisp white shirt, leaning casually through an open glass office doorway, holding a stainless steel insulated thermos cup in his left hand while raising his right thumb and index finger close together in a smug "just a tiny tweak" gesture, wearing an overly friendly patronizing smile. Genuine human East Asian skin micro-texture with fine laugh lines, natural realistic indoor lighting, strictly NOT 3D CG, NOT CGI, NOT anime.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action deadpan Chinese workplace comedy, crisp realistic office lighting.

  [Integrated Multimodal Description]
  Medium static shot with slight handheld micro-shake on the smiling boss (S1) standing in the office doorway. (S1) casually takes a quick sip from his steel thermos cup, looks forward with an overwhelmingly cheerful and deadly confident grin, pinches his thumb and index finger together to gesture "just a tiny change", and says smoothly, <d>[Chinese] 小杰啊，非常棒！不过咱们把配色改成五彩斑斓的黑，明天一早发我哈！ </d> He gives a cheerful encouraging nod and wink at the end.

  [Overall Soundscape]
  Soft metallic click of a thermos lid, quiet office room tone, and at the exact moment he finishes saying "五彩斑斓的黑", a sharp comedic vinyl record scratch followed by a heavy dramatic low bass thud.

  [Non-Diegetic Music]
  Upbeat quirky pizzicato comedic strings that abruptly cut off with the record scratch into dead awkward silence.
  ```

---

## 第二集：《健身房里的顶级凡尔赛》

### Shot 2A — 主演「大壮」（12步 MOSS 剧照）
- **文件**：`cast_ep2_s1_dazhuang.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Hasselblad X2D 55mm bright sunlit modern penthouse gym lighting. A skinny, overly dramatic 23-year-old East Asian guy wearing a flashy neon-trimmed black athletic tank top, oversized silver over-ear headphones, and a red headband, standing aggressively over a gleaming chrome barbell resting on the rubber gym floor, slapping white chalk dust between his palms with an intense overly serious Olympic-champion scowl. Genuine human East Asian skin micro-texture, flying white chalk particles catching natural window sunlight, realistic gym equipment in background, strictly NOT 3D CG, NOT CGI, NOT anime.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action physical slapstick comedy, bright modern sunlit gym.

  [Integrated Multimodal Description]
  The camera tracks down slightly at medium speed as the overly confident skinny guy (S1) dramatically claps his chalky hands together sending a puff of white chalk into the air, bends down to grip the barbell with fierce intensity, and shouts proudly, <d>[Chinese] 哼！区区两百公斤，看我今天把它轻松拿捏！ </d> He pulls upward with all his might, his face turning red and knees trembling violently, yet the barbell does not budge a single millimeter, and he squeaks in panic, <d>[Chinese] 呃啊！怎么焊地上了？！ </d>

  [Overall Soundscape]
  Loud confident hand clap, dramatic puff of gym chalk, intense grunting strain, metallic rattle of the unmoving bar, and a comical descending slide whistle sound the moment he fails to lift it.

  [Non-Diegetic Music]
  Epic heroic orchestral war drums that abruptly stop mid-beat and collapse into a goofy sad trombone wah-wah note.
  ```

### Shot 2B — 主演「小雅」（12步 MOSS 剧照）
- **文件**：`cast_ep2_s2_xiaoya.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Sony A7RV 85mm f/1.4 GM bright natural gym window light, creamy optical bokeh. A stylish, effortlessly cool 22-year-old East Asian young woman with a sleek high ponytail and loose framing strands, wearing a fitted cream zip-up athletic track jacket, standing relaxed in a modern sunlit gym holding an iced boba milk tea cup with a straw in one hand, looking slightly off-camera to the left with a raised eyebrow and deadpan amused expression. Genuine human East Asian skin micro-texture with fine natural pores, natural daylight catchlights in eyes, strictly NOT 3D CG, NOT CGI, NOT anime.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action deadpan Chinese comedy, bright natural gym sunlight.

  [Integrated Multimodal Description]
  The camera pushes in with small amplitude at slow speed toward the unimpressed young woman (S1). (S1) casually takes a loud slow sip from her iced boba milk tea, looks sideways off-camera with a totally deadpan unbothered expression, raises one eyebrow, and says dryly in a calm flat tone, <d>[Chinese] 同学，你刚才提的是还没装片儿的空杆，而且你踩到自己鞋带了。 </d> She blinks slowly and takes another calm sip.

  [Overall Soundscape]
  Distinct slurp of sipping boba milk tea through a straw, quiet ambient gym room tone, followed by a crisp comedic "ding" chime and two dry awkward cricket chirps after her punchline.

  [Non-Diegetic Music]
  Dead silence during her dialogue for maximum comedic contrast, ending with a cheeky two-note plucked bass sting.
  ```

---

## 第三集：《深夜十一点的减肥誓言》

### Shot 3A — 主演「林小圆 · 发誓版」（12步 MOSS 剧照）
- **文件**：`cast_ep3_s1_oath.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Contax T2 35mm warm cozy late-night apartment dining room lighting, subtle Kodak Portra 400 film grain. A lively expressive 24-year-old East Asian young woman with a messy casual top bun and soft wispy bangs, wearing a cozy cream knit loungewear sweater, sitting solemnly at a wooden dining table at 11 PM with only a single plain green cucumber on a white ceramic plate in front of her, raising her right hand in a dramatic solemn vow while staring fiercely straight into the camera. Genuine human East Asian skin micro-texture with natural warm lamp glow, authentic lived-in apartment background, strictly NOT 3D CG, NOT CGI, NOT anime.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action mock-heroic Chinese comedy, warm late-night dining room lighting.

  [Integrated Multimodal Description]
  The camera pushes in dramatically at slow speed toward the fiercely determined young woman (S1). Sitting in front of her lone green cucumber, (S1) raises her right hand higher in a solemn courtroom oath, narrows her eyes like a warrior going into battle, and declares loudly with dramatic gravity, <d>[Chinese] 从今晚十一点起，我绝对不再碰一口夜宵！谁吃谁是小狗！ </d> She slams her left palm firmly onto the table in absolute conviction.

  [Overall Soundscape]
  Warm quiet apartment night ambiance, a resounding dramatic palm slap on the wooden table, and a deep solemn temple-bell resonance underscoring her oath.

  [Non-Diegetic Music]
  Grand, overly dramatic heroic symphony strings swelling passionately as she swears her vow.
  ```

### Shot 3B — 主演「林小圆 · 真香打脸版」（12步 MOSS 剧照）
- **文件**：`cast_ep3_s2_crayfish.png` (`1280x704`)
- **MOSS Prompt**：
  `Authentic raw real-life candid movie still, Contax T2 35mm direct warm flash late-night apartment dining room, subtle film grain. The same lively 24-year-old East Asian young woman with a messy top bun and wispy bangs wearing the same cozy cream knit loungewear sweater, sitting at the same wooden dining table now completely covered with a steaming huge red platter of glossy spicy Sichuan crayfish, sizzling street BBQ skewers, and an icy glass of cola, wearing clear disposable plastic gloves holding a bright red spicy crayfish in each hand with a tiny smudge of chili oil near her smiling cheek, caught red-handed looking hilariously joyful and unapologetic at the camera. Genuine human East Asian skin micro-texture, realistic rising steam and flash highlights on chili oil, strictly NOT 3D CG, NOT CGI, NOT anime.`
- **MiniMax H3 I2V 导演指令**：
  ```text
  Live-action hilarious Chinese comedy smash-cut, warm lively flash dining lighting.

  [Integrated Multimodal Description]
  Medium static shot with energetic slight handheld shake. Caught red-handed behind a steaming feast of spicy red crayfish and BBQ skewers, (S1) wearing clear plastic gloves happily takes a big bite of crayfish, looks straight into the camera with puffed cheeks and zero shame, waves both crayfish claws enthusiastically, and cheerfully shouts while chewing, <d>[Chinese] 汪！汪汪！这麻辣小龙虾太香了，当小狗我也认了！ </d> She laughs gleefully and dives back into eating.

  [Overall Soundscape]
  An abrupt comedic vinyl record scratch smashing the previous mood, sizzling BBQ platter crackle, crisp plastic glove rustling, joyful munching sounds, and lively playful giggling.

  [Non-Diegetic Music]
  Bouncy, cheeky, upbeat comedic jazz brass and playful marimba groove kicking in joyfully right after the record scratch.
  ```
