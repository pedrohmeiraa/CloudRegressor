import pandas as pd
import numpy as np

# ======== Função auxiliar ========
def calcular_media_k_mais_proximos(dicionario, tip_entrada, k):
    if not (1 <= k <= len(dicionario)):
        raise ValueError("kNeighbors deve estar entre 1 e o tamanho do dicionário")

    mais_proximos = sorted(
        dicionario,
        key=lambda item: abs(item['typicality'] - tip_entrada)
    )[:k]

    xs = [item['x'] for item in mais_proximos]
    media_x = np.mean(xs, axis=0)

    return media_x


class DataCloud:
	N=0

	def __init__(self,x):
		self.n=1
		self.mean=x
		self.variance=0
		self.pertinency=1
		self.neighbors_data = []  # <- Lista de dicionários com 'x' e 'typicality'
		self.mean_k_neighbors = x
		self.history_mean_k_neighbors = []
		self.iteration_count = 0
		DataCloud.N+=1
	
	def addDataCloud(self,x):
		self.n=2
		self.mean=(self.mean+x)/2
		self.variance=((np.linalg.norm(self.mean-x))**2)
	
	def updateDataCloud(self,n,mean,variance):
		self.n=n
		self.mean=mean
		self.variance=variance

	def update_neighbors_data(self, x, typicality, listNeighbors, windowReset):
		self.iteration_count += 1

		# Reinicializa a lista se atingiu o limite windowReset
		if self.iteration_count >= windowReset:
			self.neighbors_data = []
			self.iteration_count = 0

		new_entry = {"x": x, "typicality": typicality}
		self.neighbors_data.append(new_entry)
		self.neighbors_data.sort(key=lambda item: item["typicality"], reverse=True)

		if len(self.neighbors_data) > listNeighbors:
			self.neighbors_data.pop()

		self.mean_k_neighbors = calcular_media_k_mais_proximos(self.neighbors_data, typicality, 1)
		self.history_mean_k_neighbors.append(self.mean_k_neighbors)


class CloudRegressor:
	c= np.array([DataCloud(0)],dtype=DataCloud)
	alfa= np.array([0.0],dtype=float)
	intersection = np.zeros((1,1),dtype=int)
	listIntersection = np.zeros((1),dtype=int)
	matrixIntersection = np.zeros((1,1),dtype=int)
	relevanceList = np.zeros((1),dtype=int)
	k=1
	cloud_statistics_history = []
	
	def __init__(self, m, nClouds, listNeighbors, kNeighbors, windowReset):
		CloudRegressor.m = m
		CloudRegressor.nClouds = nClouds
		CloudRegressor.listNeighbors = listNeighbors
		CloudRegressor.kNeighbors = kNeighbors
		CloudRegressor.windowReset = windowReset  # <- novo parâmetro paar reset
		CloudRegressor.c = np.array([DataCloud(0)],dtype=DataCloud)
		CloudRegressor.alfa= np.array([0.0],dtype=float)
		CloudRegressor.intersection = np.zeros((1,1),dtype=int)
		CloudRegressor.listIntersection = np.zeros((1),dtype=int)
		CloudRegressor.relevanceList = np.zeros((1),dtype=int)
		CloudRegressor.matrixIntersection = np.zeros((1,1),dtype=int)
		CloudRegressor.k_neighbors_history = []
		CloudRegressor.df_neighbors_iter = pd.DataFrame()
		CloudRegressor.k=1
		CloudRegressor.classIndex = [[1.0],[1.0]]
		CloudRegressor.numberOfClouds = []
		CloudRegressor.argMax = []
		CloudRegressor.Tipicidades = []
		CloudRegressor.flagStop = False
		CloudRegressor.cloud_statistics_history = []
		CloudRegressor.records = []
		CloudRegressor.df_means = pd.DataFrame()
		CloudRegressor.epsilon = 1e-8
    		

	def mergeClouds(self):
		i=0
		if (CloudRegressor.flagStop):
			while(i<len(CloudRegressor.listIntersection)-1):
				merge=False
				j=i+1
				while(j<len(CloudRegressor.listIntersection)):
					#print("i",i,"j",j,"l",np.size(CloudRegressor.listIntersection),"m",np.size(CloudRegressor.matrixIntersection),"c",np.size(CloudRegressor.c))
					if(CloudRegressor.listIntersection[i] == 1 and CloudRegressor.listIntersection[j] == 1):
						CloudRegressor.matrixIntersection[i,j] = CloudRegressor.matrixIntersection[i,j] + 1
					nI = CloudRegressor.c[i].n
					nJ = CloudRegressor.c[j].n
					meanI = CloudRegressor.c[i].mean
					meanJ = CloudRegressor.c[j].mean
					varianceI = CloudRegressor.c[i].variance
					varianceJ = CloudRegressor.c[j].variance
					nIntersc = CloudRegressor.matrixIntersection[i,j]
					if (nIntersc > (nI - nIntersc) or nIntersc > (nJ - nIntersc)):
						merge = True
						#update values
						n = nI + nJ - nIntersc
						mean = ((nI * meanI) + (nJ * meanJ))/(nI + nJ)
						variance = ((nI - 1) * varianceI + (nJ - 1) * varianceJ)/(nI + nJ - 2)
						newCloud = DataCloud(mean)
						newCloud.updateDataCloud(n,mean,variance)
						#atualizando lista de interseção
						CloudRegressor.listIntersection = np.concatenate((CloudRegressor.listIntersection[0 : i], np.array([1]), CloudRegressor.listIntersection[i + 1 : j],CloudRegressor.listIntersection[j + 1 : np.size(CloudRegressor.listIntersection)]),axis=None)
						#atualizando lista de data clouds 
						CloudRegressor.c = np.concatenate((CloudRegressor.c[0 : i ], np.array([newCloud]), CloudRegressor.c[i + 1 : j],CloudRegressor.c[j + 1 : np.size(CloudRegressor.c)]),axis=None)
						#update  intersection matrix
						M0 = CloudRegressor.matrixIntersection
						#Remover linhas 
						M1=np.concatenate((M0[0 : i , :],np.zeros((1,len(M0))),M0[i + 1 : j, :],M0[j + 1 : len(M0), :]))
						#remover colunas
						M1=np.concatenate((M1[:, 0 : i ],np.zeros((len(M1),1)),M1[:, i+1 : j],M1[:, j+1 : len(M0)]),axis=1)
						#calculando nova coluna
						col = (M0[:, i] + M0[:, j])*(M0[: , i]*M0[:, j] != 0)
						col = np.concatenate((col[0 : j], col[j + 1 : np.size(col)]))
						#calculando nova linha
						lin = (M0[i, :]+M0[j, :])*(M0[i, :]*M0[j, :] != 0)
						lin = np.concatenate((lin[ 0 : j], lin[j + 1 : np.size(lin)]))
						#atualizando coluna
						M1[:,i]=col
						#atualizando linha
						M1[i,:]=lin
						M1[i, i + 1 : j] = M0[i, i + 1 : j] + M0[i + 1 : j, j].T;   
						CloudRegressor.matrixIntersection = M1
					j += 1
				if(merge):
					i = 0
				else:
					i += 1
				
	def run(self,X):
	
		CloudRegressor.listIntersection = np.zeros((np.size(CloudRegressor.c)),dtype=int)
		if CloudRegressor.k==1:
			CloudRegressor.c[0]=DataCloud(X)
			CloudRegressor.argMax.append(0)
		elif CloudRegressor.k==2:
			CloudRegressor.c[0].addDataCloud(X)
			CloudRegressor.argMax.append(0)
		elif CloudRegressor.k>=3:
			i=0
			createCloud = True
			CloudRegressor.alfa = np.zeros((np.size(CloudRegressor.c)),dtype=float)
			for data in CloudRegressor.c:
				n= data.n + 1
				mean = ((n-1)/n)*data.mean + (1/n)*X
				variance = ((n-1)/n)*data.variance +(1/n)*((np.linalg.norm(X-mean))**2)
				#eccentricity=(1/n)+((mean-X).T.dot(mean-X))/(n*variance)
				eccentricity = (1/n) + ((mean - X).T.dot(mean - X)) / (n * (variance + CloudRegressor.epsilon))
				#diff = mean - X
				#ccentricity = (1/n) + (np.dot(diff, diff)) / (n * (variance + CloudRegressor.epsilon))
				typicality = 1 - eccentricity
				norm_eccentricity = eccentricity/2
				norm_typicality = typicality/(CloudRegressor.k-2)
				#print(norm_eccentricity)
				if(norm_eccentricity<=(CloudRegressor.m**2 +1)/(2*n)):
					data.updateDataCloud(n,mean,variance)
					CloudRegressor.alfa[i] = norm_typicality
					createCloud= False
					CloudRegressor.listIntersection.itemset(i,1)
				else:
					CloudRegressor.alfa[i] = norm_typicality
					CloudRegressor.listIntersection.itemset(i,0)
				# Atualiza a lista de vizinhos com (x, typicality)
				CloudRegressor.Tipicidades.append(norm_typicality)
				data.update_neighbors_data(X, norm_typicality, CloudRegressor.listNeighbors, CloudRegressor.windowReset)
				i+=1
			
			#if(createCloud): // Como estava
			if (createCloud and (len(CloudRegressor.c) < CloudRegressor.nClouds)):
				CloudRegressor.c = np.append(CloudRegressor.c,DataCloud(X))
				CloudRegressor.listIntersection = np.insert(CloudRegressor.listIntersection,i,1)
				CloudRegressor.matrixIntersection = np.pad(CloudRegressor.matrixIntersection, ((0,1),(0,1)), 'constant', constant_values=(0)) 
			if (len(CloudRegressor.c) == CloudRegressor.nClouds):
				CloudRegressor.flagStop = True
			self.mergeClouds()
			CloudRegressor.relevanceList = CloudRegressor.alfa /np.sum(CloudRegressor.alfa)
			CloudRegressor.argMax.append(np.argmax(CloudRegressor.relevanceList))
			CloudRegressor.classIndex.append(CloudRegressor.alfa) 
		
		CloudRegressor.numberOfClouds.append(len(CloudRegressor.c))

		# Cálculo das médias k-vizinhos por DataCloud ##########################
		stats_this_iteration = []
		all_neighbors_records = []  # Para acumular registros dos vizinhos dessa iteração
		for cloud_idx, cloud in enumerate(CloudRegressor.c):
			if hasattr(cloud, 'neighbors_data') and cloud.neighbors_data:
				# Pega os k vizinhos mais próximos em relação ao último typicality do ponto
				# Aqui assumo que queremos usar o último 'typicality' inserido na nuvem
				tip_entrada = cloud.neighbors_data[-1]['typicality']
				k_vizinhos = sorted(
					cloud.neighbors_data,
					key=lambda item: abs(item['typicality'] - tip_entrada)
				)[:CloudRegressor.kNeighbors]

				xs = np.array([entry['x'] for entry in k_vizinhos])

				# SALVAR xs em DataFrame
				for idx, x_vec in enumerate(xs):
					record = {
						'iteration': CloudRegressor.k,
						'cloud_index': cloud_idx,
						'neighbor_rank': idx  # posição na lista dos k vizinhos
					}
					# Adiciona cada dimensão de x_vec como coluna
					for dim_idx, val in enumerate(x_vec):
						record[f'x_dim_{dim_idx}'] = val
					all_neighbors_records.append(record)

				tips = np.array([entry['typicality'] for entry in k_vizinhos])

				# Média aritmética
				mean_arit = np.mean(xs, axis=0)

				# Ajuste para evitar peso zero
				tips = np.where(tips == 0, 1, tips)

				# Média ponderada
				mean_pond = np.average(xs, axis=0, weights=tips)

				stats_this_iteration.append({
					'mean_arit': mean_arit,
					'mean_pond': mean_pond
				})
			else:
				stats_this_iteration.append({
					'mean_arit': None,
					'mean_pond': None
				})
		
		# Atualiza o DataFrame cumulativo com os vizinhos desta iteração
		df_neighbors_iter_new = pd.DataFrame(all_neighbors_records)
		if CloudRegressor.df_neighbors_iter.empty:
			CloudRegressor.df_neighbors_iter = df_neighbors_iter_new
		else:
			CloudRegressor.df_neighbors_iter = pd.concat(
				[CloudRegressor.df_neighbors_iter, df_neighbors_iter_new],
				ignore_index=True
			)		
		
		CloudRegressor.cloud_statistics_history.append(stats_this_iteration)

		CloudRegressor.records = []
		for iteration_idx, clouds in enumerate(CloudRegressor.cloud_statistics_history, start=1):
			for cloud_idx, cloud_stats in enumerate(clouds):
				mean_arit = cloud_stats['mean_arit']
				mean_pond = cloud_stats['mean_pond']

				# Garantimos que não seja None
				if mean_arit is not None and mean_pond is not None:
					# Transformamos os arrays para listas
					mean_arit = mean_arit.tolist()
					mean_pond = mean_pond.tolist()

					# Criamos um dicionário base
					row = {
						'iteration': iteration_idx,
						'cloud_index': cloud_idx,
					}

					# Adicionamos cada dimensão como uma coluna separada
					for i, val in enumerate(mean_arit):
						row[f'mean_arit_{i}'] = val
					for i, val in enumerate(mean_pond):
						row[f'mean_pond_{i}'] = val

					CloudRegressor.records.append(row)

		# Criamos o DataFrame final
		CloudRegressor.df_means = pd.DataFrame(CloudRegressor.records)
		df_aux = pd.DataFrame()
		#df_means.rename(columns={"mean_arit_0":"mean_arit_x", "mean_arit_1":"mean_arit_y", "mean_pond_0":"mean_pond_x", "mean_pond_1":"mean_pond_y"}, inplace=True)
		#df_means.head()
		######################################################################################
			
		CloudRegressor.k=CloudRegressor.k+1