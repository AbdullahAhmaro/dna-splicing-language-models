# Glossary: the technical words of the report

_Every technical word in `docs/REPORT.md`, one line each, in simple words. Numbers here are the
report's. Written on 1 Jan 2027._

## Biology

- **DNA**: the text of life, written with four letters.
- **letter (base)**: one of A, C, G, T; the smallest unit of DNA.
- **genome**: all the DNA of one living thing.
- **chromosome** (chr1 to chr22, X, Y): one long piece of the genome.
- **gene**: a stretch of DNA that the cell copies to make a product, most often a protein.
- **protein**: a working molecule of the cell, built from a gene's message.
- **exon**: a part of a gene that is kept in the message.
- **intron**: a part of a gene, between two exons, that is cut out.
- **splicing**: cutting out the introns and joining the exons.
- **splice site**: a place where the cell cuts, at the border of an exon and an intron.
- **donor**: the splice site where an intron starts; we mark the last letter of the exon before it.
- **acceptor**: the splice site where an intron ends; we mark the first letter of the exon after it.
- **GT and AG**: the letters with which almost every intron starts (GT) and ends (AG).
- **message (mRNA)**: the copy of a gene, without its introns, that the cell reads to build a protein.
- **transcript**: one version of a gene's message; a gene can have several, with different exons.
- **species**: one kind of living thing, such as human or mouse.

## Data

- **MANE (MANE Select)**: a list with one agreed main transcript for each human gene.
- **GENCODE**: a catalogue of all known human transcripts.
- **canonical transcript**: the transcript that a catalogue picks as the main one of a gene.
- **GRCh38, GRCh37 (assembly)**: two editions of the text of the human genome; GRCh38 is the newer one.
- **window**: a piece of 6,000 letters cut from a gene; one training example.
- **label**: the right answer for one letter: 0 none, 1 acceptor, 2 donor.
- **"none"**: the label of a letter that is not a splice site (99.8% of the letters).
- **ignore (−100)**: a letter left out of the loss, because it is a site of another transcript or next to one.
- **split**: the division of the data into train, validation and test, here by whole chromosomes.
- **train**: the data the model learns from.
- **validation**: data the model never learns from, used to decide when to stop and to choose between variants (chr2).
- **test**: data used only to report the final scores (chr1, 3, 20, 21).
- **share of the train genes**: a part of the train genes (25% or 50%), drawn at random as whole genes.
- **near-copy**: a test gene whose text is almost the same as a train gene's.
- **leak**: test information that reaches the model during training and makes a score too good.
- **benchmark**: a fixed set of data with a fixed score, used to compare models.

## Model

- **token**: a piece of 6 letters; the unit the DNA model reads.
- **`<cls>`**: an extra start token that the DNA model puts in front of every window.
- **language model**: a model trained to fill in hidden pieces of a text, here of DNA.
- **DNA model (backbone)**: the big pre-trained language model that turns tokens into vectors; the code calls it the backbone.
- **Nucleotide Transformer (NT-v2-50M, NT-v2-500M, NT 2.5B)**: the family of DNA models we use; the number says how many weights a model has.
- **transformer**: the kind of network these models are; in it every token can look at every other token of the window.
- **pre-training**: the first training of the DNA model by its makers, on many genomes, with no labels.
- **vector**: a list of numbers; the DNA model gives one for each token (512 or 1,024 numbers).
- **head**: the small network we put on top of the DNA model; it turns the vectors into 3 scores for every letter.
- **MLP**: a head of two simple layers that looks at one token at a time.
- **U-Net (1-D)**: a head that also looks at the neighbouring tokens along the window, first coarsely and then finely.
- **layer**: one step of computation inside a network.
- **weights (parameters)**: the numbers inside a network that training changes.
- **matrix (matrices)**: a table of numbers.
- **score**: a raw number the head gives for a class; higher means more likely.
- **softmax**: the step that turns a letter's 3 scores into 3 probabilities that add up to 1.
- **probability**: a number from 0 to 1 that says how sure the model is.
- **shape**: the size of a table of numbers, such as 6,000 × 3.

## Training

- **training**: changing the weights, step by step, so that the loss gets smaller.
- **loss**: one number that says how wrong the model is on a set of letters.
- **cross-entropy**: the loss we use; it is small when the model gives the true label a high probability.
- **frozen**: not trained; the weights stay as they are.
- **fine-tuning**: training a pre-trained model further on our task.
- **full fine-tuning**: fine-tuning in which every weight of the DNA model changes.
- **LoRA**: fine-tuning in which the model's own weights stay fixed and only small added matrices learn.
- **rank**: the size of LoRA's added matrices (8 here); a larger rank means more weights to train.
- **learning rate**: how big each training step is.
- **warm-up**: starting with a very small learning rate and raising it over the first steps.
- **cosine learning rate**: lowering the learning rate smoothly towards zero during training.
- **gradient clipping**: a limit on the size of one training step, so that one bad batch cannot throw the model off.
- **batch**: the windows used for one training step (13 windows here).
- **step**: one update of the weights, from one batch. In section 6, "step" also means one of the four jumps.
- **epoch**: one round of training, after which the model is checked on validation; here 29,713 windows.
- **one pass**: seeing every train window once; here 5.2 epochs.
- **kept epoch (early stopping)**: the epoch with the lowest validation loss; its weights are the model we keep.
- **overfitting**: the model keeps getting better on the train data but no longer on new data.
- **seed**: the number that starts the random choices of a run; another seed gives a slightly different model.
- **run**: one training of one model, with one config and one seed.
- **recipe**: all the settings of a training run together.
- **stage**: one of the two parts of our training: first only the head (DNA model frozen), then LoRA.
- **config (config file)**: the file that holds all the settings of a run.
- **focal loss**: a loss that gives more weight to the letters the model gets wrong.
- **class weights**: making the site letters count more than the "none" letters in the loss.
- **collapse (breaking down)**: a sudden jump of the loss during training that spoils the model for a while.
- **train top-k (train sample)**: top-k measured on a fixed sample of train windows, to compare with validation.

## Scoring

- **top-k**: the score we report: the share of a gene's k true sites that are among the model's k highest letters.
- **k**: the number of true sites of one type in a gene; the model gets that many picks.
- **pick**: a letter the model chooses as a site.
- **hit**: a pick that lands on a true site.
- **±2 rule**: a pick counts as a hit if a true site is at most 2 letters away.
- **pooled**: added up over all genes: all hits divided by all true sites.
- **accuracy**: the share of letters labelled right; useless here, because 99.8% of them are "none".
- **any-transcript score**: top-k in which a pick on a site of any known transcript also counts as a hit.
- **scoring**: the way a model's output is turned into a score.
- **SpliceAI**: the best-known earlier splice-site model; we ran its published version for comparison.
- **context**: the letters around a letter that a model reads to judge it (SpliceAI: 10,000).

## Statistics and experiments

- **mean of 3 seeds**: the average score of three runs that differ only in the seed.
- **SD (standard deviation)**: how much the seeds' scores differ from each other.
- **95% interval (confidence interval)**: the range that holds the score 95 times out of 100 when the genes are drawn again; it shows how much a score depends on which genes were tested.
- **bootstrap**: how we get that interval: the score of 2,000 random re-draws of the genes.
- **paired comparison (paired difference)**: comparing two models gene by gene on the same genes, which makes the difference much more certain.
- **control**: an extra run that changes only one thing, to show what caused a gain.
- **baseline**: the model that a new variant is compared with.
- **the rule, the bar**: what counts as a gain, written down before the results: at least 0.005, with both intervals above 0.
- **ensemble**: the average of the probabilities of several trained models.
- **token shifts**: reading a gene several times, each time moved by 1 to 5 letters, and averaging.
- **window offsets**: reading a gene a second time with the windows moved by 1,500 letters, and averaging.
- **learning curve**: how the score changes with the amount of train data.
- **doubling**: going from 25% to 50%, or from 50% to 100%, of the train genes.
- **limit**: something the results do not show or cannot rule out.
- **hidden Markov model**: a simple probabilistic model of a chain of states, here "exon" and "intron".
- **decoder**: the step that turns per-letter probabilities into one whole chain of exons and introns.

## Other

- **cluster**: the college's computers with graphics cards, where the runs are made.
- **commit**: a saved state of the code and documents in git, with its date.
- **GB**: gigabyte, a unit of computer memory.
