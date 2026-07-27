population = []

class DNA:
	def __init__(self,length):
		self.genes = []
		self.fitness = 0
		for i in range(length):
			self.genes.append('s')