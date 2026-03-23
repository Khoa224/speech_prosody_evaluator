import sys
def my_except_hook(exctype, value, traceback):
        print('There has been an error in the system')
sys.excepthook = my_except_hook
import warnings
if not sys.warnoptions:
    warnings.simplefilter("ignore")
import parselmouth
from parselmouth.praat import call, run_file
import glob
import errno
import csv,sys
import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)
import time
import os
from subprocess import check_output
from sklearn import preprocessing
import pickle
from scipy.stats import binom
from scipy.stats import ks_2samp
from scipy.stats import ttest_ind
from pandas import read_csv

pathy = r"D:\work\IDE\PyCharm\test_myprosody\Speechat"

# Configure these paths before running
audio_file_path = r"D:\work\IDE\PyCharm\test_myprosody\Speechat\dataset\audioFiles\VCTK\p225_001.wav"  # Change this to your audio file path
levvel = 50  # Difficulty level (0-100)

# Validate the file path
if not os.path.exists(audio_file_path):
    print(f"Error: File not found at {audio_file_path}")
    sys.exit(1)

if not audio_file_path.lower().endswith('.wav'):
    print("Error: File must be a .wav file")
    sys.exit(1)

pa00=pathy+"/"+"dataset"+"/"+"audioFiles"+"/"
pa0=audio_file_path  # Use the provided audio file path directly
pa1=pathy+"/"+"dataset"+"/"+"datanewchi22.csv"
pa2=pathy+"/"+"dataset"+"/"+"stats.csv"
pa3=pathy+"/"+"dataset"+"/"+"datacorrP.csv"
pa4=pathy+"/"+"dataset"+"/"+"datanewchi.csv"
pa5=pathy+"/"+"dataset"+"/"+"datanewchi33.csv"
pa6=pathy+"/"+"dataset"+"/"+"datanewchi33.csv"
pa7=pathy+"/"+"dataset"+"/"+"datanewchi44.csv"
pa8=pathy+"/"+"dataset"+"/"+"essen"+"/"+"MLTRNL.praat"
pa9=pathy+"/"+"dataset"+"/"+"essen"+"/"+"myspsolution.praat"

rere=pa0

print("===========================================")
print("Processing audio file:", audio_file_path)
print("===========================================")


result_array = np.empty((0, 100))
path = pa0
files = glob.glob(path)
result_array = np.empty((0, 27))

try:
	def mysppron(m,p,q):
		sound=m
		sourcerun=p 
		path=q
		objects= run_file(sourcerun, -20, 2, 0.3, "yes",sound,path, 80, 400, 0.01, capture_output=True)
		print (objects[0]) # This will print the info from the sound object, and objects[0] is a parselmouth.Sound object
		z1=str( objects[1]) # This will print the info from the textgrid object, and objects[1] is a parselmouth.Data object with a TextGrid inside
		z2=z1.strip().split()
		z3=int(z2[13]) # will be the integer number 10
		z4=float(z2[14]) # will be the floating point number 8.3
		db= binom.rvs(n=10,p=z4,size=10000)
		a=np.array(db)
		b=np.mean(a)*100/10
		print ("Pronunciation_posteriori_probability_score_percentage= :%.2f" % (b))
		return;
	
	def myspp(m,p,q):
		sound=m
		sourcerun=p 
		path=q
		objects= run_file(sourcerun, -20, 2, 0.3, "yes",sound,path, 80, 400, 0.01, capture_output=True)
		print (objects[0]) # This will print the info from the sound object, and objects[0] is a parselmouth.Sound object
		z1=str( objects[1]) # This will print the info from the textgrid object, and objects[1] is a parselmouth.Data object with a TextGrid inside
		z2=z1.strip().split()
		z3=int(z2[13]) # will be the integer number 10
		z4=float(z2[14]) # will be the floating point number 8.3
		db= binom.rvs(n=10,p=z4,size=10000)
		a=np.array(db)
		b=np.mean(a)*100/10
		return b
	
	def myspgend(m,p,q):
		sound=m
		sourcerun=p 
		path=q
		objects= run_file(sourcerun, -20, 2, 0.3, "yes",sound,path, 80, 400, 0.01, capture_output=True)
		print (objects[0]) # This will print the info from the sound object, and objects[0] is a parselmouth.Sound object
		z1=str( objects[1]) # This will print the info from the textgrid object, and objects[1] is a parselmouth.Data object with a TextGrid inside
		z2=z1.strip().split()
		z3=float(z2[8]) # will be the integer number 10
		z4=float(z2[7]) # will be the floating point number 8.3 
		
		if z4<=114:
			g=101
			j=3.4
		elif z4>114 and z4<=135:
			g=128
			j=4.35
		elif z4>135 and z4<=163:
			g=142
			j=4.85
		elif z4>163 and z4<=197:
			g=182
			j=2.7
		elif z4>197 and z4<=226:
			g=213
			j=4.5
		elif z4>226:
			g=239
			j=5.3
		else:
			print("Voice not recognized")
			exit()
		def teset(a,b,c,d):
			d1=np.random.wald(a, 1, 1000)
			d2=np.random.wald(b,1,1000)
			d3=ks_2samp(d1, d2)
			c1=np.random.normal(a,c,1000)
			c2=np.random.normal(b,d,1000)
			c3=ttest_ind(c1,c2)
			y=([d3[0],d3[1],abs(c3[0]),c3[1]])
			return y
		nn=0
		mm=teset(g,j,z4,z3)
		while (mm[3]>0.05 and mm[0]>0.04 or nn<5):
		   mm=teset(g,j,z4,z3)
		   nn=nn+1
		nnn=nn
		if mm[3]<=0.09:
			mmm=mm[3]
		else:
			mmm=0.35
		if z4>97 and z4<=114:
			print("a Male, mood of speech: Showing no emotion, normal, p-value/sample size= :%.2f" % (mmm), (nnn)) 
		elif z4>114 and z4<=135:
			print("a Male, mood of speech: Reading, p-value/sample size= :%.2f" % (mmm), (nnn))
		elif z4>135 and z4<=163:
			print("a Male, mood of speech: speaking passionately, p-value/sample size= :%.2f" % (mmm), (nnn))
		elif z4>163 and z4<=197:
			print("a female, mood of speech: Showing no emotion, normal, p-value/sample size= :%.2f" % (mmm), (nnn))
		elif z4>197 and z4<=226:
			print("a female, mood of speech: Reading, p-value/sample size= :%.2f" % (mmm), (nnn))
		elif z4>226 and z4<=245:
			print("a female, mood of speech: speaking passionately, p-value/sample size= :%.2f" % (mmm), (nnn))
		else:
			print("Voice not recognized")
	
	for soundi in files:
		objects= run_file(pa8, -20, 2, 0.3, "yes", soundi, pa00, 80, 400, 0.01, capture_output=True)
		#print (objects[0]) # This will print the info from the sound object, and objects[0] is a parselmouth.Sound object
		z1=( objects[1]) # This will print the info from the textgrid object, and objects[1] is a parselmouth.Data object with a TextGrid inside
		z3=z1.strip().split()
		z2=np.array([z3])
		result_array=np.append(result_array,[z3], axis=0)
		
	np.savetxt(pa1,result_array, fmt='%s',delimiter=',')

	#Data and features analysis 
	df = pd.read_csv(pa1,
						 names = ['avepauseduratin','avelongpause','speakingtot','avenumberofwords','articulationrate','inpro','f1norm','mr','q25',
								  'q50','q75','std','fmax','fmin','vowelinx1','vowelinx2','formantmean','formantstd','nuofwrds','npause','ins',
								  'fillerratio','xx','xxx','totsco','xxban','speakingrate'],na_values='?')
	scoreMLdataset=df.drop(['xxx','xxban'], axis=1)
	scoreMLdataset.to_csv(pa7, header=False,index = False)
	newMLdataset=df.drop(['avenumberofwords','f1norm','inpro','q25','q75','vowelinx1','nuofwrds','npause','xx','totsco','xxban','speakingrate','fillerratio'], axis=1)
	newMLdataset.to_csv(pa5, header=False,index = False)
	namess=nms = ['avepauseduratin','avelongpause','speakingtot','articulationrate','mr',
								  'q50','std','fmax','fmin','vowelinx2','formantmean','formantstd','ins',
								  'xxx']
	df1 = pd.read_csv(pa5,
							names = namess)
	df33=df1.drop(['xxx'], axis=1)
	array = df33.values.astype(float)
	# Guard against zero / negative Praat outputs before log to avoid -inf / float32 overflow
	# avepauseduratin=0 is possible (no pauses), but log(0)=-inf. 
	# 1e-9 -> -20.7 (huge outlier), 1e-3 -> -6.9 (reasonable min value).
	array = np.where(array <= 0, 1e-3, array)
	array = np.log(array)
	array = np.nan_to_num(array, nan=0.0, posinf=1e3, neginf=-1e3)
	x = array[:,0:13]
	print(" ")
	print(" ")
	print("===========================================")
	p=pa0
	c=pa9
	a=pa00
	bi=myspp(p,c,a)
	if bi<levvel:
		mysppron(p,c,a)
		print("Try again, unnatural-sounding speech detected. No further result.")
		sys.exit(1)

	mysppron(p,c,a)
	myspgend(p,c,a)
	
	print(" ")
	print(" ")
	print("====================================================================================================")
	print("HERE ARE THE RESULTS, your spoken language level (speaking skills).")
	print("a: just started, a1: beginner, a2: elementary, b1: intermediate, b2: upper intermediate, c: master") 
	print("====================================================================================================")

	# Define models to test with their names and accuracies (from training with normalization)
	models_to_test = [
		("CART (Decision Tree)", "CART_model.sav", "74.88%"),
		("KNN (K-Nearest Neighbors)", "KNN_model.sav", "64.24%"),
		("LDA (Linear Discriminant Analysis)", "LDA_model.sav", "63.00%"),
		("LR (Logistic Regression)", "LR_model.sav", "66.58%"),
		("NB (Naive Bayes)", "NB_model.sav", "55.67%"),
		("SVM (Support Vector Machine)", "SVN_model.sav", "69.89%")
	]

	print("\n" + "=" * 80)
	print("MODEL PREDICTIONS AND PROBABILITY DISTRIBUTIONS")
	print("=" * 80)

	all_predictions = []
	all_probabilities = []
	# Equal weights for all models (1.0 each)
	model_weights = {
		"CART (Decision Tree)": 1.0,
		"KNN (K-Nearest Neighbors)": 1.0,
		"LDA (Linear Discriminant Analysis)": 1.0,
		"LR (Logistic Regression)": 1.0,
		"NB (Naive Bayes)": 1.0,
		"SVM (Support Vector Machine)": 1.0
	}

	for model_name, model_file, accuracy in models_to_test:
		filename = pathy + "/" + "dataset" + "/" + "essen" + "/" + model_file
		try:
			model = pickle.load(open(filename, 'rb'))

			# Get prediction
			predictions = model.predict(x)
			all_predictions.append((model_name, predictions[0], model_weights[model_name]))

			print(f"\n{model_name}")
			print(f"  Accuracy: {accuracy}")
			print(f"  Prediction: {predictions[0]}")

			# Check if model has predict_proba method for probability distribution
			if hasattr(model, 'predict_proba'):
				probabilities = model.predict_proba(x)
				classes = model.classes_ if hasattr(model, 'classes_') else None

				if classes is not None and len(classes) > 0:
					print(f"  Probability distribution:")
					for cls, prob in zip(classes, probabilities[0]):
						print(f"    {cls}: {prob:.4f} ({prob*100:.2f}%)")
					all_probabilities.append((model_name, dict(zip(classes, probabilities[0])), model_weights[model_name]))
				else:
					print(f"  Probability distribution: {probabilities[0]}")
			else:
				print(f"  (Probability distribution not available for this model type)")

		except FileNotFoundError:
			print(f"\n{model_name}")
			print(f"  ERROR: Model file not found - {model_file}")
		except Exception as e:
			print(f"\n{model_name}")
			print(f"  ERROR: {type(e).__name__} - {str(e)}")

	print("\n" + "=" * 80)

	# Ensemble Prediction - Equal Weight Voting (Majority Vote)
	if len(all_predictions) > 0:
		print("\n" + "=" * 80)
		print("ENSEMBLE PREDICTION (Equal Weight - Majority Vote)")
		print("=" * 80)

		# Count votes (equal weight)
		from collections import defaultdict
		votes = defaultdict(float)
		for model_name, prediction, weight in all_predictions:
			votes[prediction] += weight

		# Get ensemble prediction
		ensemble_prediction = max(votes.items(), key=lambda x: x[1])[0]
		total_weight = sum(votes.values())

		print("\nVotes by class (each model = 1 vote):")
		for cls in sorted(votes.keys()):
			percentage = (votes[cls] / total_weight) * 100
			print(f"  {cls}: {int(votes[cls])} votes ({percentage:.1f}%)")

		print(f"\n>>> FINAL ENSEMBLE PREDICTION: {ensemble_prediction}")
		print(f"    Confidence: {(votes[ensemble_prediction]/total_weight)*100:.1f}%")

		# Average probabilities from models that provide them
		if len(all_probabilities) > 0:
			avg_probs = defaultdict(float)
			total_prob_weight = 0

			for model_name, probs, weight in all_probabilities:
				total_prob_weight += weight
				for cls, prob in probs.items():
					avg_probs[cls] += prob * weight

			print("\n   Average probability distribution (equal weight):")
			for cls in sorted(avg_probs.keys()):
				avg_prob = avg_probs[cls] / total_prob_weight
				print(f"     {cls}: {avg_prob:.4f} ({avg_prob*100:.2f}%)")

		print("=" * 80)


except Exception as e:
	print(" ")
	print(" ")
	print("===========================================")
	print("An error occurred during processing:")
	print(f"Error type: {type(e).__name__}")
	print(f"Error message: {str(e)}")
	print("===========================================")
	import traceback
	traceback.print_exc()
print("===========================================")
print("PROCESSING COMPLETE")
